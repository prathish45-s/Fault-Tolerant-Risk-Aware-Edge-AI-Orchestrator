"""Live Docker integration checks for the five orchestration actions."""

import argparse
import base64
import csv
import json
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone

import requests


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "experiments", "results")
IMAGE_PATH = os.path.join(ROOT, "experiments", "test_images", "samoyed.jpg")
DOCKER = os.getenv(
    "DOCKER_EXE",
    r"C:\Users\prathish\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe",
)
BASE_URL = os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000").rstrip("/")
EDGE_CONTAINERS = (
    "edge-node-1-low",
    "edge-node-2-medium",
    "edge-node-3-high",
)

TASK_COLUMNS = [
    "run_id", "task_id", "execution_attempt_id", "attempt_status", "seed", "scenario_id",
    "algorithm", "assigned_node", "selected_model", "decision_action",
    "original_model_id", "replacement_model_id", "source_node_id", "decision_reason",
    "queue_wait_ms", "network_ms", "inference_ms", "end_to_end_latency_ms",
    "ground_truth_label", "predicted_label", "accuracy_result",
    "deadline_result", "completion_status", "recovery_attempt",
    "recovery_success", "created_at", "dispatched_at", "started_at",
    "completed_at", "result_accepted",
]

RECOVERY_COLUMNS = [
    "run_id", "task_id", "fault_time", "detection_time", "decision_time",
    "recovery_execution_start", "restoration_time", "recovery_action",
    "success", "recovery_time_ms", "source_node_id", "target_node_id",
]


def docker(*args, check=True):
    result = subprocess.run(
        [DOCKER, *args],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if check and result.returncode:
        raise RuntimeError(
            f"docker {' '.join(args)} failed ({result.returncode}): "
            f"{result.stderr.strip()}"
        )
    return result


def request(method, path, **kwargs):
    response = requests.request(method, f"{BASE_URL}{path}", timeout=kwargs.pop("timeout", 10), **kwargs)
    response.raise_for_status()
    return response.json()


def wait_state(task_id, timeout=180):
    deadline = time.time() + timeout
    latest = None
    while time.time() < deadline:
        state = request("GET", "/state", timeout=5)
        latest = next((task for task in state["tasks"] if task["taskId"] == task_id), None)
        if latest and latest["status"] in ("COMPLETED", "FAILED"):
            return latest
        time.sleep(0.25)
    raise TimeoutError(f"Task {task_id} did not finish; last state={latest}")


def wait_attempts(task_id, count, timeout=90, wait_for_results=False):
    deadline = time.time() + timeout
    while time.time() < deadline:
        events = request("GET", "/events", timeout=5)
        attempts = [item for item in events["execution_attempts"] if item["task_id"] == task_id]
        if len(attempts) >= count and (
            not wait_for_results
            or all(item.get("completed_at") is not None for item in attempts[:count])
        ):
            return attempts
        time.sleep(0.5)
    raise TimeoutError(f"Expected {count} attempts for {task_id}, got {attempts}")


def wait_for_accepted_attempts(task_id, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        events = request("GET", "/events", timeout=5)
        attempts = [
            item for item in events["execution_attempts"]
            if item["task_id"] == task_id
        ]
        if any(item.get("accepted") for item in attempts):
            return attempts
        time.sleep(0.5)
    raise TimeoutError(f"No accepted result attempt for {task_id}: {attempts}")


def capture_container_stats(names):
    captured = {}
    for name in names:
        result = docker(
            "stats", "--no-stream",
            "--format", "{{.Name}},{{.CPUPerc}},{{.MemUsage}}",
            name,
            check=False,
        )
        captured[name] = result.stdout.strip() if result.returncode == 0 else None
    return captured


def submit_task(
    run_id,
    image_b64,
    model,
    accuracy,
    deadline,
    assigned=None,
    ground_truth_label="Samoyed",
):
    payload = {
        "task_id": f"{run_id}-{uuid.uuid4().hex[:8]}",
        "deadline_ms": deadline,
        "min_accuracy_pct": accuracy,
        "model_id": model,
        "image_base64": image_b64,
        "algorithm": "PROPOSED_RISK_AWARE",
    }
    if ground_truth_label is not None:
        payload["ground_truth_label"] = ground_truth_label
    if assigned:
        payload["assigned_node_id"] = assigned
    started = time.time()
    submitted = request("POST", "/tasks/submit", json=payload, timeout=15)
    submitted["client_submit_started_at"] = started
    submitted["original_model_id"] = model
    submitted["decision"]["original_model_id"] = model
    return submitted


def append_csv(path, new_rows, columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing_rows = []
    existing_columns = []
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_columns = list(reader.fieldnames or [])
            existing_rows = list(reader)
    all_columns = list(dict.fromkeys(existing_columns + columns))
    temporary = path + ".tmp"
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerows(new_rows)
    os.replace(temporary, path)


def compact_task(task):
    evidence = dict(task)
    input_meta = dict(evidence.get("inputDataMeta") or {})
    input_meta.pop("image_base64", None)
    evidence["inputDataMeta"] = input_meta
    return evidence


def task_rows_for(run_id, task, attempts, decision):
    input_meta = task.get("inputDataMeta") or {}
    recovery = int(task.get("retryCount", 0)) > 0
    rows = []
    for attempt in attempts:
        ended = attempt.get("result_received_at")
        end_to_end = (
            (task["completedAt"] - task["createdAt"]) * 1000.0
            if task.get("completedAt") else None
        )
        rows.append({
            "run_id": run_id,
            "task_id": task["taskId"],
            "execution_attempt_id": attempt["execution_attempt_id"],
            "attempt_status": (
                "COMPLETED" if ended is not None
                else "INTERRUPTED" if attempt.get("started_at") is not None
                else "NOT_STARTED"
            ),
            "seed": None,
            "scenario_id": f"LIVE_{decision['action']}",
            "algorithm": "PROPOSED_RISK_AWARE",
            "assigned_node": attempt["node_id"],
            "selected_model": attempt["model_id"],
            "decision_action": attempt["decision_action"],
            "original_model_id": decision.get("original_model_id"),
            "replacement_model_id": task.get("modelId"),
            "source_node_id": (
                decision.get("source_node_id") or attempt.get("node_id")
            ),
            "decision_reason": decision.get("rationale"),
            "queue_wait_ms": None,
            "network_ms": attempt.get("network_latency_ms"),
            "inference_ms": attempt.get("execution_time_ms"),
            "end_to_end_latency_ms": end_to_end,
            "ground_truth_label": input_meta.get("ground_truth_label"),
            "predicted_label": attempt.get("predicted_label"),
            "accuracy_result": (
                100.0 if attempt["accuracy_outcome"] else 0.0
            ) if attempt.get("accuracy_outcome") is not None else None,
            "deadline_result": (
                "SLA_MET" if not task.get("slaViolated", False)
                else "DEADLINE_VIOLATED"
            ),
            "completion_status": task["status"],
            "recovery_attempt": recovery,
            "recovery_success": (
                recovery and task["status"] == "COMPLETED"
                and attempt.get("accepted") is True
            ),
            "created_at": task.get("createdAt"),
            "dispatched_at": attempt.get("dispatched_at"),
            "started_at": attempt.get("started_at"),
            "completed_at": ended,
            "result_accepted": attempt.get("accepted"),
        })
    return rows


def execute_live_suite():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not os.path.isfile(IMAGE_PATH):
        raise FileNotFoundError(f"Validation image not found: {IMAGE_PATH}")
    request("GET", "/health")
    with open(IMAGE_PATH, "rb") as handle:
        image_b64 = base64.b64encode(handle.read()).decode("ascii")

    suite_id = datetime.now(timezone.utc).strftime("live-%Y%m%dT%H%M%SZ")
    report = {
        "suite_id": suite_id,
        "started_at": time.time(),
        "image": os.path.relpath(IMAGE_PATH, ROOT),
        "ground_truth_label": "Samoyed",
        "tests": {},
        "limitations": [],
    }
    initial_events = request("GET", "/events")
    original_recovery_ids = {
        item.get("decision_id") for item in initial_events["recovery_events"]
    }
    action_rows = []
    all_task_rows = []
    recovery_rows = []

    # KEEP: ordinary risk-aware placement on an available edge node.
    run_id = f"{suite_id}-keep"
    submitted = submit_task(
        run_id, image_b64, "mobilenet_v3_small", 60.0, 10000.0,
        assigned="edge-node-2",
    )
    decision = submitted["decision"]
    keep_task = wait_state(submitted["task"]["task_id"])
    keep_attempts = wait_attempts(
        keep_task["taskId"], 1, wait_for_results=True
    )
    assert decision["action"] == "KEEP", decision
    assert keep_task["status"] == "COMPLETED", compact_task(keep_task)
    assert keep_attempts[0]["inference_source"] == "actual_neural_network"
    assert keep_attempts[0]["accepted"], keep_attempts
    report["tests"]["KEEP"] = {
        "passed": True,
        "decision": decision,
        "task": compact_task(keep_task),
        "attempts": keep_attempts,
    }
    all_task_rows.extend(task_rows_for(run_id, keep_task, keep_attempts, decision))

    # KEEP above warms MobileNet on this CPU agent; the P95 midpoint isolates
    # model selection from cold-start and network-latency noise.
    run_id = f"{suite_id}-switch-model"
    registry_state = request("GET", "/state")
    model_profiles = {
        profile["id"]: profile
        for profile in registry_state["models"]
        if profile["id"] in ("mobilenet_v3_small", "resnet18")
    }
    if set(model_profiles) != {"mobilenet_v3_small", "resnet18"}:
        raise AssertionError("Runtime registry does not expose both evaluated models")
    ordered_profiles = sorted(
        model_profiles.values(),
        key=lambda profile: profile["expectedLatencyMs"]["medium"],
    )
    faster_profile, slower_profile = ordered_profiles
    fast_validation_accuracy = faster_profile.get(
        "validationAccuracyPct", faster_profile["top1AccuracyPct"]
    )
    slow_validation_accuracy = slower_profile.get(
        "validationAccuracyPct", slower_profile["top1AccuracyPct"]
    )
    min_accuracy = min(fast_validation_accuracy, slow_validation_accuracy)
    edge_node = next(
        node for node in registry_state["nodes"]
        if node["nodeId"] == "edge-node-2"
    )
    network_latency = float(edge_node.get("networkLatencyMs", 0.0))
    fast_latency = faster_profile["expectedLatencyMs"]["medium"]
    slow_latency = slower_profile["expectedLatencyMs"]["medium"]
    switch_deadline = network_latency + (fast_latency + slow_latency) / 2.0
    if (
        not fast_latency < switch_deadline - network_latency < slow_latency
    ):
        raise AssertionError(
            "Measured model latency profiles do not leave a feasible "
            "SWITCH_MODEL deadline on the medium-tier node"
        )
    submitted = submit_task(
        run_id,
        image_b64,
        slower_profile["id"],
        min_accuracy,
        switch_deadline,
        assigned="edge-node-2",
        ground_truth_label=None,
    )
    decision = submitted["decision"]
    switched_task = wait_state(submitted["task"]["task_id"])
    switch_attempts = wait_attempts(switched_task["taskId"], 1)
    switch_state = request("GET", "/state")
    assert decision["action"] == "SWITCH_MODEL", decision
    assert decision["selected_model_id"] == faster_profile["id"], decision
    assert switched_task["status"] == "COMPLETED", compact_task(switched_task)
    assert switch_attempts[0]["model_id"] == faster_profile["id"], switch_attempts
    assert switch_attempts[0]["inference_source"] == "actual_neural_network"
    assert switch_attempts[0]["device_type"] == "cpu", switch_attempts
    assert (
        switch_attempts[0]["checkpoint_sha256"]
        == faster_profile["checkpointSha256"]
    ), switch_attempts
    assert switched_task["modelId"] == faster_profile["id"]
    assert switched_task["measuredAccuracyPct"] is None, compact_task(switched_task)
    assert switched_task.get("inputDataMeta", {}).get("groundTruthLabel") is None
    assert switched_task["executionTimeMs"] <= switched_task["deadlineMs"], compact_task(switched_task)
    assert not switched_task["slaViolated"], compact_task(switched_task)
    assert any(
        item["taskId"] == switched_task["taskId"]
        and item["action"] == "SWITCH_MODEL"
        for item in switch_state["decisions"]
    ), switch_state["decisions"]
    report["tests"]["SWITCH_MODEL"] = {
        "passed": True,
        "decision": decision,
        "task": compact_task(switched_task),
        "attempts": switch_attempts,
        "original_model_id": submitted["original_model_id"],
        "replacement_model_id": switched_task["modelId"],
        "source_node_id": switch_attempts[0]["node_id"],
        "checkpoint_sha256": switch_attempts[0]["checkpoint_sha256"],
        "reason": decision["rationale"],
        "validation_profile": {
            "faster_model_accuracy_pct": fast_validation_accuracy,
            "slower_model_accuracy_pct": slow_validation_accuracy,
            "latency_profile_tier": "medium",
            "fast_expected_latency_ms": fast_latency,
            "slow_expected_latency_ms": slow_latency,
            "minimum_accuracy_pct": min_accuracy,
        },
        "latency_ms": switch_attempts[0]["execution_time_ms"],
        "started_at": switch_attempts[0]["started_at"],
        "completed_at": switch_attempts[0]["result_received_at"],
        "model_accuracy_basis": (
            "Oxford-IIIT Pet validation-set accuracy; per-request accuracy is "
            "unknown because no ground-truth label was supplied"
        ),
    }
    all_task_rows.extend(task_rows_for(run_id, switched_task, switch_attempts, decision))

    # REPLICATE: an injected application-level CPU fault raises the starting
    # node into the engine's high-risk replication region. Each worker performs
    # a real inference with its own attempt ID.
    run_id = f"{suite_id}-replicate"
    request(
        "POST",
        "/fault",
        json={
            "node_id": "edge-node-1",
            "fault_type": "cpu_overload",
            "params": {"cpu_percent": 85.0},
        },
    )
    before_stats = capture_container_stats(
        ("edge-node-1-low", "edge-node-2-medium", "edge-node-3-high")
    )
    submitted = submit_task(
        run_id, image_b64, "resnet18", 70.0, 10000.0, assigned="edge-node-1"
    )
    decision = submitted["decision"]
    replicated_task = wait_state(submitted["task"]["task_id"])
    replica_attempts = wait_attempts(
        replicated_task["taskId"],
        2,
        timeout=240,
        wait_for_results=True,
    )
    after_stats = capture_container_stats(
        ("edge-node-1-low", "edge-node-2-medium", "edge-node-3-high")
    )
    accepted_attempts = [item for item in replica_attempts if item.get("accepted")]
    suppressed_attempts = [
        item for item in replica_attempts
        if not item.get("accepted") and "DUPLICATE_SUPPRESSED" in str(item.get("reason"))
    ]
    assert decision["action"] == "REPLICATE", decision
    assert replicated_task["status"] == "COMPLETED", compact_task(replicated_task)
    assert len(accepted_attempts) == 1, replica_attempts
    assert len(suppressed_attempts) == 1, replica_attempts
    assert all(item["inference_source"] == "actual_neural_network" for item in replica_attempts)
    request("POST", "/fault", json={"node_id": "edge-node-1", "fault_type": "clear"})
    report["tests"]["REPLICATE"] = {
        "passed": True,
        "decision": decision,
        "task": compact_task(replicated_task),
        "attempts": replica_attempts,
        "container_stats_before": before_stats,
        "container_stats_after": after_stats,
        "accepted_result_count": len(accepted_attempts),
        "duplicate_suppressed_count": len(suppressed_attempts),
    }
    all_task_rows.extend(task_rows_for(run_id, replicated_task, replica_attempts, decision))

    # CLOUD_FALLBACK: stop all edge containers, wait for real heartbeat timeout,
    # then submit. The task must execute on the independent cloud-worker service.
    for name in EDGE_CONTAINERS:
        docker("stop", name)
    time.sleep(8.0)
    unavailable_state = request("GET", "/state")
    assert all(not node["isAvailable"] for node in unavailable_state["nodes"]), unavailable_state["nodes"]
    run_id = f"{suite_id}-cloud-fallback"
    submitted = submit_task(
        run_id, image_b64, "mobilenet_v3_small", 60.0, 10000.0
    )
    decision = submitted["decision"]
    cloud_task = wait_state(submitted["task"]["task_id"], timeout=240)
    cloud_attempts = wait_attempts(cloud_task["taskId"], 1, timeout=30)
    assert decision["action"] == "CLOUD_FALLBACK", decision
    assert decision["target_node_id"] == "cloud-worker-1", decision
    assert cloud_task["status"] == "COMPLETED", compact_task(cloud_task)
    assert cloud_attempts[0]["node_id"] == "cloud-worker-1", cloud_attempts
    assert cloud_attempts[0]["inference_source"] == "actual_neural_network"
    assert cloud_attempts[0]["device_type"] == "cpu"
    report["tests"]["CLOUD_FALLBACK"] = {
        "passed": True,
        "decision": decision,
        "task": compact_task(cloud_task),
        "attempts": cloud_attempts,
        "actual_agent": "independent cloud-worker-1 Docker container",
        "api_request_total_ms": (
            cloud_task["completedAt"] - submitted["task"]["created_at"]
        ) * 1000.0,
    }
    all_task_rows.extend(task_rows_for(run_id, cloud_task, cloud_attempts, decision))
    for name in EDGE_CONTAINERS:
        docker("start", name)
    time.sleep(5.0)

    # MIGRATE: assign to edge-node-1, record the fault timestamp, and stop the
    # actual container. Recovery must detect missed heartbeats and re-execute.
    run_id = f"{suite_id}-migrate"
    submitted = submit_task(
        run_id, image_b64, "resnet18", 60.0, 10000.0, assigned="edge-node-1"
    )
    task_id = submitted["task"]["task_id"]
    fault_info = request(
        "POST",
        "/fault-events/start",
        json={"node_id": "edge-node-1", "fault_type": "docker_container_stop"},
    )
    docker("stop", "edge-node-1-low")
    migrated_task = wait_state(task_id, timeout=240)
    migration_attempts = wait_for_accepted_attempts(task_id, timeout=60)
    events = request("GET", "/events")
    new_recovery_events = [
        event for event in events["recovery_events"]
        if event.get("decision_id") not in original_recovery_ids
        and event.get("task_id") == task_id
    ]
    migration_event = next(
        (
            event for event in new_recovery_events
            if event.get("source_node_id") == "edge-node-1"
            and event.get("fault_time") == fault_info["fault_time"]
        ),
        None,
    )
    assert migrated_task["status"] == "COMPLETED", compact_task(migrated_task)
    assert migrated_task["assignedNodeId"] != "edge-node-1", compact_task(migrated_task)
    assert migration_event is not None, new_recovery_events
    assert migration_event["recovery_action"] == "MIGRATE", migration_event
    assert migration_event["success"], migration_event
    assert migration_event["recovery_execution_start"] is not None, migration_event
    assert migration_event["first_valid_result_time"] is not None, migration_event
    assert any(
        item["node_id"] == migration_event["target_node_id"]
        and item.get("accepted")
        for item in migration_attempts
    ), migration_attempts
    assert new_recovery_events, events["recovery_events"]
    report["tests"]["MIGRATE"] = {
        "passed": True,
        "decision": submitted["decision"],
        "task": compact_task(migrated_task),
        "attempts": migration_attempts,
        "recovery_events": new_recovery_events,
        "primary_recovery_event": migration_event,
        "description": "task reassignment and re-execution from the original input; not live container checkpoint migration",
    }
    all_task_rows.extend(task_rows_for(run_id, migrated_task, migration_attempts, submitted["decision"]))
    for event in new_recovery_events:
        recovery_rows.append({
            "run_id": run_id,
            "task_id": event["task_id"],
            "fault_time": event["fault_time"],
            "detection_time": event["detection_time"],
            "decision_time": event["decision_time"],
            "recovery_execution_start": event["recovery_execution_start"],
            "restoration_time": event["first_valid_result_time"],
            "recovery_action": event["recovery_action"],
            "success": event["success"],
            "recovery_time_ms": event["recovery_time_ms"],
            "source_node_id": event["source_node_id"],
            "target_node_id": event["target_node_id"],
        })
    docker("start", "edge-node-1-low")
    time.sleep(5.0)

    report["finished_at"] = time.time()
    report["tests"]["REPLICATE"]["resource_overhead_note"] = (
        "Container CPU/RAM snapshots bracket both real inference executions; "
        "edge-node-1 used CPU and edge-node-3 used CUDA. Per-attempt GPU memory "
        "and energy are not exposed by the task result API."
    )
    with open(os.path.join(RESULTS_DIR, f"{suite_id}.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    append_csv(os.path.join(RESULTS_DIR, "task_events.csv"), all_task_rows, TASK_COLUMNS)
    append_csv(
        os.path.join(RESULTS_DIR, "recovery_events.csv"),
        recovery_rows,
        RECOVERY_COLUMNS,
    )

    return report


def restore_edge_containers():
    for name in EDGE_CONTAINERS:
        state = docker("inspect", "--format", "{{.State.Running}}", name)
        if state.stdout.strip().lower() != "true":
            docker("start", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=BASE_URL)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    args = parser.parse_args()
    BASE_URL = args.api.rstrip("/")
    RESULTS_DIR = os.path.abspath(args.results_dir)
    try:
        result = execute_live_suite()
    finally:
        restore_edge_containers()
    print(json.dumps({
        "suite_id": result["suite_id"],
        "tests": {name: item["passed"] for name, item in result["tests"].items()},
    }, indent=2))
