"""Run a small real-inference matrix and validate its linked CSV evidence."""

import argparse
import base64
import csv
import json
import math
import os
import random
import subprocess
import time
import uuid

import requests


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_PATH = os.path.join(ROOT, "experiments", "test_images", "samoyed.jpg")
DEFAULT_OUTPUT = os.path.join(ROOT, "experiments", "results", "smoke-validation")
SCENARIOS = {
    "S1": None,
    "S2": ("cpu_overload", {"cpu_percent": 96.0}),
    "S3": ("ram_overload", {"ram_percent": 92.0}),
    "S4": ("network_failure", {"latency_ms": 450.0}),
    "S5": ("stop_node", {}),
}
ALGORITHMS = (
    "ROUND_ROBIN",
    "LEAST_LOADED",
    "FIXED_THRESHOLD",
    "PROPOSED_RISK_AWARE",
)
RUN_COLUMNS = (
    "run_id", "paired_block_id", "seed", "scenario_id", "algorithm", "run_order",
    "tasks_submitted", "tasks_completed", "tasks_failed", "mean_e2e_latency_ms",
    "sla_violations", "run_duration_seconds", "throughput_tasks_per_s",
    "median_e2e_latency_ms", "p95_e2e_latency_ms", "mean_inference_latency_ms",
    "completion_rate_pct", "task_failure_rate_pct", "sla_success_rate_pct",
    "mean_accuracy_pct", "recovery_attempt_count", "recovery_success_count",
    "recovery_success_rate_pct",
    "mean_recovery_time_ms", "migration_count", "model_switch_count",
    "replication_count", "cloud_fallback_count",
    "initial_state_reset", "initial_state_snapshot_json", "final_state_snapshot_json",
)
TASK_COLUMNS = (
    "run_id", "task_id", "execution_attempt_id", "attempt_status", "seed", "scenario_id", "algorithm",
    "assigned_node", "selected_model", "decision_action", "inference_ms",
    "end_to_end_latency_ms", "ground_truth_label", "predicted_label",
    "accuracy_result", "deadline_result", "completion_status", "recovery_attempt", "recovery_success",
    "created_at", "dispatched_at", "started_at", "completed_at", "result_accepted",
)
RECOVERY_COLUMNS = (
    "run_id", "task_id", "fault_time", "detection_time", "decision_time",
    "restoration_time", "recovery_action", "success", "recovery_time_ms",
    "source_node_id", "target_node_id",
)


def get_json(base_url, path, timeout=10):
    response = requests.get(f"{base_url}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def post_json(base_url, path, payload, timeout=15):
    response = requests.post(f"{base_url}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


RESET_CONTAINERS = (
    "edge-ai-orchestrator", "edge-node-1-low", "edge-node-2-medium",
    "edge-node-3-high", "cloud-worker-1",
)


def docker_snapshot(docker_executable, base_url):
    state = get_json(base_url, "/state", timeout=15)
    nodes = {node["nodeId"]: node for node in state.get("nodes", [])}
    if state.get("cloudWorker"):
        nodes[state["cloudWorker"]["nodeId"]] = state["cloudWorker"]
    container_by_node = {
        "edge-node-1": "edge-node-1-low",
        "edge-node-2": "edge-node-2-medium",
        "edge-node-3": "edge-node-3-high",
        "cloud-worker-1": "cloud-worker-1",
    }
    engine = {}
    for node_id, container in container_by_node.items():
        result = subprocess.run(
            [docker_executable, "stats", "--no-stream", "--format",
             "{{.CPUPerc}},{{.MemUsage}}", container],
            capture_output=True, text=True, timeout=20,
        )
        if result.returncode:
            raise RuntimeError(f"Docker stats failed for {container}: {result.stderr.strip()}")
        cpu_text, memory_text = result.stdout.strip().split(",", 1)
        engine[node_id] = {
            "cpu_percent": float(cpu_text.strip().rstrip("%")),
            "memory_usage": memory_text.strip(),
        }
    return {
        "captured_at_epoch": time.time(),
        "api_nodes": nodes,
        "docker_engine_stats": engine,
    }


def restore_initial_state(docker_executable, base_url, timeout=150):
    result = subprocess.run(
        [docker_executable, "restart", *RESET_CONTAINERS],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"Docker restart failed: {result.stderr.strip()}")
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            get_json(base_url, "/health", timeout=5)
            last = docker_snapshot(docker_executable, base_url)
            nodes = list(last["api_nodes"].values())
            if len(nodes) >= 4 and all(
                node.get("isAvailable")
                and int(node.get("activeTasks") or 0) == 0
                and int(node.get("consecutiveFailures") or 0) == 0
                and float(node.get("cpuPercent") or 0) < 80
                and float(node.get("ramPercent") or 0) < 85
                for node in nodes
            ):
                return last
        except (requests.RequestException, RuntimeError, ValueError):
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Containers did not return to the specified baseline: {last}")


def write_rows(path, columns, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def wait_for_task(base_url, task_id, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = get_json(base_url, "/state", timeout=10)
        task = next((item for item in state["tasks"] if item["taskId"] == task_id), None)
        if task and task["status"] in ("COMPLETED", "FAILED"):
            return task
        time.sleep(0.25)
    raise TimeoutError(f"Task {task_id} did not reach a terminal state")


def run_matrix(base_url, output_dir, seed, tasks_per_run, scenarios=None,
               restore_state=False, docker_executable="docker.exe"):
    scenarios = scenarios or SCENARIOS
    if not os.path.isfile(IMAGE_PATH):
        raise FileNotFoundError(IMAGE_PATH)
    get_json(base_url, "/health")
    with open(IMAGE_PATH, "rb") as handle:
        image_b64 = base64.b64encode(handle.read()).decode("ascii")

    run_rows = []
    task_rows = []
    recovery_rows = []
    run_order = 0
    algorithm_order = random.Random(seed).sample(ALGORITHMS, len(ALGORITHMS))
    for scenario_id, fault in scenarios.items():
        for algorithm in algorithm_order:
            run_order += 1
            run_id = (
                f"{scenario_id}-seed-{seed:02d}-{algorithm}-"
                f"{uuid.uuid4().hex[:8]}"
            )
            paired_block_id = f"{scenario_id}-seed-{seed:02d}"
            task_ids = []
            decisions = {}
            initial_snapshot = (
                restore_initial_state(docker_executable, base_url)
                if restore_state else None
            )
            run_started = time.perf_counter()
            try:
                if fault:
                    fault_type, params = fault
                    post_json(base_url, "/fault", {
                        "node_id": "edge-node-1",
                        "fault_type": fault_type,
                        "params": params,
                    })
                    time.sleep(0.25)

                for task_index in range(tasks_per_run):
                    task_id = f"{run_id}-task-{task_index:02d}"
                    submission = post_json(base_url, "/tasks/submit", {
                        "task_id": task_id,
                        "deadline_ms": 60000.0,
                        "min_accuracy_pct": 60.0,
                        "model_id": "mobilenet_v3_small",
                        "image_base64": image_b64,
                        "ground_truth_label": "Samoyed",
                        "algorithm": algorithm,
                    })
                    task_ids.append(task_id)
                    decisions[task_id] = submission["decision"]

                final_tasks = [
                    wait_for_task(base_url, task_id, timeout=240)
                    for task_id in task_ids
                ]
                events = get_json(base_url, "/events")
                final_snapshot = (
                    docker_snapshot(docker_executable, base_url)
                    if restore_state else None
                )
                attempts_by_task = {}
                for attempt in events["execution_attempts"]:
                    if attempt["task_id"] in task_ids:
                        attempts_by_task.setdefault(attempt["task_id"], []).append(attempt)

                for task in final_tasks:
                    task_id = task["taskId"]
                    attempts = attempts_by_task.get(task_id, [])
                    if task["status"] == "COMPLETED" and not attempts:
                        raise AssertionError(f"Completed task {task_id} has no execution attempt")
                    if task["status"] == "COMPLETED":
                        accepted_actual_attempts = [
                            attempt for attempt in attempts
                            if attempt.get("accepted") is True
                            and attempt.get("inference_source") == "actual_neural_network"
                        ]
                        if not accepted_actual_attempts:
                            raise AssertionError(
                                f"Completed task {task_id} has no accepted actual-inference attempt"
                            )
                    for attempt in attempts:
                        task_rows.append({
                            "run_id": run_id,
                            "task_id": task_id,
                            "execution_attempt_id": attempt.get("execution_attempt_id"),
                            "attempt_status": (
                                "COMPLETED" if attempt.get("result_received_at") is not None
                                else "INTERRUPTED" if attempt.get("started_at") is not None
                                else "NOT_STARTED"
                            ),
                            "seed": seed,
                            "scenario_id": scenario_id,
                            "algorithm": algorithm,
                            "assigned_node": attempt.get("node_id"),
                            "selected_model": attempt.get("model_id"),
                            "decision_action": attempt.get("decision_action") or decisions[task_id]["action"],
                            "inference_ms": attempt.get("execution_time_ms"),
                            "end_to_end_latency_ms": (
                                (task["completedAt"] - task["createdAt"]) * 1000.0
                                if task.get("completedAt") is not None else None
                            ),
                            "ground_truth_label": attempt.get("ground_truth_label"),
                            "predicted_label": attempt.get("predicted_label"),
                            "accuracy_result": (
                                100.0 if attempt["accuracy_outcome"] else 0.0
                            ) if attempt.get("accuracy_outcome") is not None else None,
                            "deadline_result": (
                                "SLA_MET" if not task.get("slaViolated", False)
                                else "DEADLINE_VIOLATED"
                            ),
                            "completion_status": task["status"],
                            "recovery_attempt": len(attempts) > 1,
                            "recovery_success": (
                                task["status"] == "COMPLETED"
                                and len(attempts) > 1
                                and attempt.get("accepted") is True
                            ),
                            "created_at": task.get("createdAt"),
                            "dispatched_at": attempt.get("dispatched_at"),
                            "started_at": attempt.get("started_at"),
                            "completed_at": attempt.get("result_received_at"),
                            "result_accepted": attempt.get("accepted"),
                        })

                run_recoveries = [
                    event for event in events["recovery_events"]
                    if event.get("task_id") in task_ids
                ]
                for event in run_recoveries:
                    recovery_rows.append({
                        "run_id": run_id,
                        "task_id": event["task_id"],
                        "fault_time": event.get("fault_time"),
                        "detection_time": event.get("detection_time"),
                        "decision_time": event.get("decision_time"),
                        "restoration_time": event.get("first_valid_result_time"),
                        "recovery_action": event.get("recovery_action"),
                        "success": event.get("success"),
                        "recovery_time_ms": event.get("recovery_time_ms"),
                        "source_node_id": event.get("source_node_id"),
                        "target_node_id": event.get("target_node_id"),
                    })

                completed = [task for task in final_tasks if task["status"] == "COMPLETED"]
                failed = [task for task in final_tasks if task["status"] == "FAILED"]
                e2e = [
                    (task["completedAt"] - task["createdAt"]) * 1000.0
                    for task in completed if task.get("completedAt") is not None
                ]
                measured_attempts = [
                    row for row in task_rows
                    if row["run_id"] == run_id and row["inference_ms"] is not None
                ]
                measured_accuracy = [
                    float(task["measuredAccuracyPct"])
                    for task in completed
                    if task.get("measuredAccuracyPct") is not None
                ]
                recovery_successes = [
                    event for event in run_recoveries if event.get("success") is True
                ]
                recovery_times = [
                    float(event["recovery_time_ms"])
                    for event in recovery_successes
                    if event.get("recovery_time_ms") is not None
                ]
                actions = [
                    attempt.get("decision_action")
                    for task_id in task_ids
                    for attempt in attempts_by_task.get(task_id, [])
                ]
                run_duration_seconds = max(
                    time.perf_counter() - run_started, 1e-9
                )
                run_rows.append({
                    "run_id": run_id,
                    "paired_block_id": paired_block_id,
                    "seed": seed,
                    "scenario_id": scenario_id,
                    "algorithm": algorithm,
                    "run_order": run_order,
                    "tasks_submitted": len(task_ids),
                    "tasks_completed": len(completed),
                    "tasks_failed": len(failed),
                    "sla_violations": len(final_tasks) - sum(
                        task["status"] == "COMPLETED"
                        and not task.get("slaViolated", False)
                        for task in final_tasks
                    ),
                    "run_duration_seconds": run_duration_seconds,
                    "throughput_tasks_per_s": (
                        len(completed) / run_duration_seconds
                    ),
                    "mean_e2e_latency_ms": sum(e2e) / len(e2e) if e2e else None,
                    "median_e2e_latency_ms": sorted(e2e)[len(e2e) // 2] if e2e else None,
                    "p95_e2e_latency_ms": sorted(e2e)[min(len(e2e) - 1, int(.95 * len(e2e)))] if e2e else None,
                    "mean_inference_latency_ms": (
                        sum(float(row["inference_ms"]) for row in measured_attempts)
                        / len(measured_attempts) if measured_attempts else None
                    ),
                    "completion_rate_pct": 100.0 * len(completed) / len(task_ids),
                    "task_failure_rate_pct": 100.0 * len(failed) / len(task_ids),
                    "sla_success_rate_pct": (
                        100.0 * sum(not task.get("slaViolated", False) for task in completed)
                        / len(task_ids)
                    ),
                    "mean_accuracy_pct": (
                        sum(measured_accuracy) / len(measured_accuracy)
                        if measured_accuracy else None
                    ),
                    "recovery_attempt_count": len(run_recoveries),
                    "recovery_success_count": len(recovery_successes),
                    "recovery_success_rate_pct": (
                        100.0 * len(recovery_successes) / len(run_recoveries)
                        if run_recoveries else None
                    ),
                    "mean_recovery_time_ms": (
                        sum(recovery_times) / len(recovery_times)
                        if recovery_times else None
                    ),
                    "migration_count": sum(action == "MIGRATE" for action in actions),
                    "model_switch_count": sum(action == "SWITCH_MODEL" for action in actions),
                    "replication_count": sum(action == "REPLICATE" for action in actions),
                    "cloud_fallback_count": sum(action == "CLOUD_FALLBACK" for action in actions),
                    "initial_state_reset": restore_state,
                    "initial_state_snapshot_json": (
                        json.dumps(initial_snapshot, separators=(",", ":"))
                        if initial_snapshot is not None else None
                    ),
                    "final_state_snapshot_json": (
                        json.dumps(final_snapshot, separators=(",", ":"))
                        if final_snapshot is not None else None
                    ),
                })
            finally:
                if fault:
                    post_json(base_url, "/fault", {
                        "node_id": "edge-node-1",
                        "fault_type": "clear",
                    })
                    time.sleep(0.5)

    os.makedirs(output_dir, exist_ok=True)
    write_rows(os.path.join(output_dir, "run_metrics_long.csv"), RUN_COLUMNS, run_rows)
    write_rows(os.path.join(output_dir, "task_events.csv"), TASK_COLUMNS, task_rows)
    write_rows(os.path.join(output_dir, "recovery_events.csv"), RECOVERY_COLUMNS, recovery_rows)
    with open(os.path.join(output_dir, "validation.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "seed": seed,
            "scenario_count": len(scenarios),
            "algorithm_count": len(ALGORITHMS),
            "tasks_per_run": tasks_per_run,
            "runs": len(run_rows),
            "actual_inference_attempts": sum(
                row["inference_ms"] is not None for row in task_rows
            ),
            "created_at": time.time(),
        }, handle, indent=2)
    validate_csv_integrity(output_dir, seed, tasks_per_run, scenarios)
    return run_rows


def validate_csv_integrity(output_dir, seed, tasks_per_run, scenarios=None):
    scenarios = scenarios or SCENARIOS
    def read(name):
        with open(os.path.join(output_dir, name), newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    runs = read("run_metrics_long.csv")
    tasks = read("task_events.csv")
    recoveries = read("recovery_events.csv")
    expected_blocks = {f"{scenario}-seed-{seed:02d}" for scenario in scenarios}
    assert len(runs) == len(scenarios) * len(ALGORITHMS)
    assert len({row["run_id"] for row in runs}) == len(runs)
    assert {row["paired_block_id"] for row in runs} == expected_blocks
    for block in expected_blocks:
        members = [row for row in runs if row["paired_block_id"] == block]
        assert {row["algorithm"] for row in members} == set(ALGORITHMS)
        assert len(members) == len(ALGORITHMS)
        assert {row["seed"] for row in members} == {str(seed)}
    by_run = {row["run_id"]: row for row in runs}
    task_ids = {row["task_id"] for row in tasks}
    assert len(task_ids) == len(scenarios) * len(ALGORITHMS) * tasks_per_run
    for row in tasks:
        assert row["run_id"] in by_run
        assert row["execution_attempt_id"]
        assert row["attempt_status"] in {"COMPLETED", "INTERRUPTED", "NOT_STARTED"}
        if row["dispatched_at"]:
            assert float(row["created_at"]) <= float(row["dispatched_at"])
        if row["attempt_status"] in {"COMPLETED", "INTERRUPTED"}:
            assert row["started_at"]
            if row["dispatched_at"]:
                assert float(row["dispatched_at"]) <= float(row["started_at"])
        if row["attempt_status"] == "COMPLETED":
            assert row["completed_at"]
            assert float(row["started_at"]) <= float(row["completed_at"])
    for row in recoveries:
        assert row["run_id"] in by_run
        assert row["task_id"] in task_ids

    def assert_metric(row, name, value):
        stored = row[name]
        if value is None:
            assert stored == "", (row["run_id"], name, stored)
        else:
            assert math.isclose(float(stored), value, rel_tol=1e-8, abs_tol=1e-8), (
                row["run_id"], name, stored, value
            )

    for run in runs:
        run_tasks = [row for row in tasks if row["run_id"] == run["run_id"]]
        run_recoveries = [
            row for row in recoveries if row["run_id"] == run["run_id"]
        ]
        per_task = {}
        for row in run_tasks:
            per_task.setdefault(row["task_id"], row)
        logical_tasks = list(per_task.values())
        completed = [row for row in logical_tasks if row["completion_status"] == "COMPLETED"]
        failed = [row for row in logical_tasks if row["completion_status"] == "FAILED"]
        e2e = [
            float(row["end_to_end_latency_ms"])
            for row in completed if row["end_to_end_latency_ms"]
        ]
        attempts_with_latency = [
            float(row["inference_ms"])
            for row in run_tasks if row["inference_ms"]
        ]
        accepted_accuracy = [
            float(row["accuracy_result"])
            for row in run_tasks
            if row["result_accepted"] == "True" and row["accuracy_result"] != ""
        ]
        successful_recoveries = [
            row for row in run_recoveries if row["success"] == "True"
        ]
        recovery_times = [
            float(row["recovery_time_ms"])
            for row in successful_recoveries if row["recovery_time_ms"]
        ]
        actions = [row["decision_action"] for row in run_tasks]
        assert int(run["tasks_submitted"]) == tasks_per_run
        assert int(run["tasks_completed"]) == len(completed)
        assert int(run["tasks_failed"]) == len(failed)
        assert int(run["sla_violations"]) == tasks_per_run - sum(
            row["deadline_result"] == "SLA_MET" for row in completed
        )
        assert float(run["run_duration_seconds"]) > 0.0
        assert_metric(
            run, "throughput_tasks_per_s",
            int(run["tasks_completed"]) / float(run["run_duration_seconds"]),
        )
        assert_metric(run, "completion_rate_pct", 100.0 * len(completed) / tasks_per_run)
        assert_metric(run, "task_failure_rate_pct", 100.0 * len(failed) / tasks_per_run)
        assert_metric(
            run, "mean_e2e_latency_ms", sum(e2e) / len(e2e) if e2e else None
        )
        assert_metric(
            run, "median_e2e_latency_ms",
            sorted(e2e)[len(e2e) // 2] if e2e else None,
        )
        assert_metric(
            run, "p95_e2e_latency_ms",
            sorted(e2e)[min(len(e2e) - 1, int(.95 * len(e2e)))] if e2e else None,
        )
        assert_metric(
            run, "mean_inference_latency_ms",
            sum(attempts_with_latency) / len(attempts_with_latency)
            if attempts_with_latency else None,
        )
        assert_metric(
            run, "sla_success_rate_pct",
            100.0 * sum(row["deadline_result"] == "SLA_MET" for row in completed)
            / tasks_per_run,
        )
        assert_metric(
            run, "mean_accuracy_pct",
            sum(accepted_accuracy) / len(accepted_accuracy)
            if accepted_accuracy else None,
        )
        assert int(run["recovery_attempt_count"]) == len(run_recoveries)
        assert int(run["recovery_success_count"]) == len(successful_recoveries)
        assert_metric(
            run, "recovery_success_rate_pct",
            100.0 * len(successful_recoveries) / len(run_recoveries)
            if run_recoveries else None,
        )
        assert_metric(
            run, "mean_recovery_time_ms",
            sum(recovery_times) / len(recovery_times) if recovery_times else None,
        )
        for metric, action in (
            ("migration_count", "MIGRATE"),
            ("model_switch_count", "SWITCH_MODEL"),
            ("replication_count", "REPLICATE"),
            ("cloud_fallback_count", "CLOUD_FALLBACK"),
        ):
            assert int(run[metric]) == sum(item == action for item in actions)
        if run.get("initial_state_reset", "").lower() == "true":
            initial = json.loads(run["initial_state_snapshot_json"])
            final = json.loads(run["final_state_snapshot_json"])
            assert len(initial["api_nodes"]) == 4
            assert len(initial["docker_engine_stats"]) == 4
            assert len(final["api_nodes"]) == 4
            assert all(
                node.get("isAvailable")
                and int(node.get("activeTasks") or 0) == 0
                and int(node.get("consecutiveFailures") or 0) == 0
                for node in initial["api_nodes"].values()
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks-per-run", type=int, default=1)
    parser.add_argument("--scenario", choices=tuple(SCENARIOS))
    parser.add_argument("--restore-initial-state", action="store_true",
                        help="Restart orchestrator and all agents before each algorithm, then wait for the same healthy empty baseline")
    parser.add_argument("--docker", default=os.getenv("DOCKER_EXE", "docker.exe"))
    args = parser.parse_args()
    scenarios = {args.scenario: SCENARIOS[args.scenario]} if args.scenario else SCENARIOS
    rows = run_matrix(
        args.api.rstrip("/"), args.output_dir, args.seed, args.tasks_per_run,
        scenarios, args.restore_initial_state, args.docker,
    )
    print(json.dumps({
        "runs": len(rows),
        "paired_blocks": len(scenarios),
        "algorithms_per_block": len(ALGORITHMS),
        "output_dir": args.output_dir,
        "initial_state_restoration": args.restore_initial_state,
    }, indent=2))


if __name__ == "__main__":
    main()
