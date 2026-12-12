"""Collect time-stamped node features and future outcomes from the live API.

No labels are synthesized: a negative label requires an available node and at
least one accepted inference attempt during the observation horizon. Windows
without enough outcome evidence are retained with a null label.
"""

import argparse
import json
import os
import time
import uuid
from datetime import datetime, timezone

import requests


FEATURE_FIELDS = (
    "cpuPercent", "cpuTrend", "ramPercent", "ramTrend",
    "networkLatencyMs", "queueLength", "activeTasks",
    "consecutiveFailures",
)


def get_json(session, url, timeout=10):
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def node_map(state):
    nodes = {node["nodeId"]: node for node in state.get("nodes", [])}
    if state.get("cloudWorker"):
        nodes[state["cloudWorker"]["nodeId"]] = state["cloudWorker"]
    return nodes


def summarize_outcome(node_id, start_time, end_time, start_node, end_nodes, events, tasks):
    if not start_node.get("isAvailable", False):
        return None, "node_unavailable_at_observation_excluded_from_binary_target", []
    end_node = end_nodes.get(node_id)
    if end_node is None:
        return None, "missing_end_node", []

    failed = (
        not end_node.get("isAvailable", False)
        or int(end_node.get("consecutiveFailures") or 0)
        > int(start_node.get("consecutiveFailures") or 0)
    )
    attempts = [
        attempt for attempt in events.get("execution_attempts", [])
        if attempt.get("node_id") == node_id
        and start_time <= float(attempt.get("dispatched_at") or 0) <= end_time
    ]
    tasks_by_id = {task.get("taskId"): task for task in tasks}
    violations = []
    accepted = []
    for attempt in attempts:
        task = tasks_by_id.get(attempt.get("task_id"), {})
        if not attempt.get("accepted"):
            continue
        accepted.append(attempt)
        created_at = task.get("createdAt", task.get("created_at"))
        deadline_ms = task.get("deadlineMs", task.get("deadline_ms"))
        result_at = attempt.get("result_received_at") or attempt.get("completed_at")
        deadline_elapsed = (
            created_at is not None and deadline_ms is not None and result_at is not None
            and (float(result_at) - float(created_at)) * 1000.0 > float(deadline_ms)
        )
        if task.get("slaViolated", task.get("sla_violated")) is True or deadline_elapsed:
            violations.append(attempt.get("execution_attempt_id"))

    if failed or violations:
        return 1, "node_failure_or_observed_sla_violation", [
            item.get("execution_attempt_id") for item in attempts
        ]
    if end_node.get("isAvailable", False) and accepted:
        return 0, "available_and_accepted_inference_without_sla_violation", [
            item.get("execution_attempt_id") for item in accepted
        ]
    return None, "no_observed_failure_or_inference_outcome", [
        item.get("execution_attempt_id") for item in attempts
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--duration-seconds", type=float, default=3600)
    parser.add_argument("--interval-seconds", type=float, default=2)
    parser.add_argument("--horizon-seconds", type=float, default=30)
    parser.add_argument("--output-dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "experiments", "results", "research_validation",
    ))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.duration_seconds <= 0 or args.interval_seconds <= 0 or args.horizon_seconds <= 0:
        parser.error("duration, interval, and horizon must be positive")
    os.makedirs(args.output_dir, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = args.output or os.path.join(args.output_dir, f"risk_observations_{run_id}.jsonl")
    api = args.api.rstrip("/")
    session = requests.Session()
    health = session.get(f"{api}/health", timeout=10)
    health.raise_for_status()
    start_monotonic = time.monotonic()
    sample_count = 0

    config_path = output + ".config.json"
    with open(config_path, "w", encoding="utf-8") as config_handle:
        json.dump({
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "api": api,
            "duration_seconds": args.duration_seconds,
            "sample_interval_seconds": args.interval_seconds,
            "label_horizon_seconds": args.horizon_seconds,
            "features": list(FEATURE_FIELDS),
            "feature_sources": "live /state node telemetry; temperature and battery deliberately excluded because sources are simulated",
            "target": "node unavailable/failure-counter increase OR an accepted inference SLA violation during future horizon",
            "negative_label_rule": "node remained available and at least one accepted inference completed within deadline during horizon",
            "unknown_label_rule": "no observed failure and no accepted inference outcome, or missing end state",
            "temporal_split_required": "split by timestamp before fitting; never random-split overlapping windows",
        }, config_handle, indent=2)

    with open(output, "a", encoding="utf-8") as handle:
        while time.monotonic() - start_monotonic < args.duration_seconds:
            start_wall = time.time()
            start_iso = datetime.now(timezone.utc).isoformat()
            start_state = get_json(session, f"{api}/state")
            start_nodes = node_map(start_state)
            time.sleep(args.horizon_seconds)
            end_wall = time.time()
            end_state = get_json(session, f"{api}/state")
            end_nodes = node_map(end_state)
            end_events = get_json(session, f"{api}/events")
            end_nodes_by_id = node_map(end_state)
            for node_id, node in start_nodes.items():
                label, reason, attempt_ids = summarize_outcome(
                    node_id, start_wall, end_wall, node,
                    end_nodes_by_id, end_events, end_state.get("tasks", []),
                )
                row = {
                    "run_id": run_id,
                    "sample_id": f"{run_id}-{sample_count:07d}-{node_id}",
                    "node_id": node_id,
                    "observed_at_utc": start_iso,
                    "observation_time_epoch": start_wall,
                    "outcome_horizon_seconds": args.horizon_seconds,
                    "future_window_end_epoch": end_wall,
                    "telemetry_source": node.get("telemetrySource"),
                    "features": {field: node.get(field) for field in FEATURE_FIELDS},
                    "label_node_failure_or_sla_violation": label,
                    "label_reason": reason,
                    "related_attempt_ids": attempt_ids,
                    "start_state_node_available": node.get("isAvailable"),
                    "end_state_node_available": end_nodes_by_id.get(node_id, {}).get("isAvailable"),
                    "start_state_risk_score": node.get("riskScore"),
                    "start_state_risk_category": node.get("riskCategory"),
                    "end_events_snapshot_epoch": end_wall,
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                handle.flush()
                sample_count += 1
            remaining = args.duration_seconds - (time.monotonic() - start_monotonic)
            if remaining > 0:
                time.sleep(min(args.interval_seconds, remaining))

    print(json.dumps({
        "status": "PASS",
        "run_id": run_id,
        "sample_count": sample_count,
        "data": os.path.abspath(output),
        "configuration": os.path.abspath(config_path),
        "ml_training_status": "NOT RUN; collected data must first meet minimum class and chronological split requirements",
    }, indent=2))


if __name__ == "__main__":
    main()
