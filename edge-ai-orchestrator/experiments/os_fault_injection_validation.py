"""Run actual inference while applying bounded OS-level CPU/RAM pressure.

The script never treats telemetry overrides as OS faults. Network shaping is
reported BLOCKED unless both `tc` and NET_ADMIN are present in the target
container. A container-stop recovery is exercised by live_recovery_validation.py.
"""

import argparse
import base64
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone

import requests


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_OUTPUT = os.path.join(ROOT, "experiments", "results", "research_validation")
IMAGE_PATH = os.path.join(HERE, "test_images", "samoyed.jpg")
TARGET_NODE = "edge-node-1"
TARGET_CONTAINER = "edge-node-1-low"
MODEL_ID = "resnet18"
FAULT_DURATION_SECONDS = 8
TASK_TIMEOUT_SECONDS = 90
CSV_COLUMNS = (
    "fault_type", "fault_time", "fault_end_time", "detection_time",
    "decision_time", "task_id", "execution_attempt_id", "task_started_at",
    "first_valid_result_time", "recovery_action", "source_node_id",
    "target_node_id", "recovery_time_ms", "inference_source", "device_type",
    "success", "cpu_before", "cpu_during", "memory_before", "memory_during",
)


def run(command, timeout=20, check=True):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {command!r}: "
            f"{result.stderr.strip()}"
        )
    return result


def docker_command(executable, *args, timeout=20, check=True):
    return run([executable, *args], timeout=timeout, check=check)


def docker_stats(executable, container):
    result = docker_command(
        executable, "stats", "--no-stream", "--format",
        "{{.CPUPerc}},{{.MemUsage}}", container,
    )
    cpu_text, memory_text = result.stdout.strip().split(",", 1)
    used_text = memory_text.split("/", 1)[0].strip()
    return {
        "cpu_percent": float(cpu_text.strip().rstrip("%")),
        "memory_used_bytes": parse_bytes(used_text),
        "raw": result.stdout.strip(),
    }


def parse_bytes(value):
    match = re.fullmatch(r"\s*([\d.]+)\s*([A-Za-z]+)\s*", value)
    if not match:
        raise ValueError(f"Unrecognized Docker memory value: {value!r}")
    number, unit = match.groups()
    scale = {"B": 1, "kB": 1000, "MB": 1000**2, "GB": 1000**3,
             "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3,
             "TiB": 1024**4}
    if unit not in scale:
        raise ValueError(f"Unsupported Docker memory unit: {unit!r}")
    return int(float(number) * scale[unit])


def wait_task(base_url, task_id, timeout=TASK_TIMEOUT_SECONDS):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = requests.get(f"{base_url}/state", timeout=10)
        response.raise_for_status()
        state = response.json()
        task = next(
            (entry for entry in state.get("tasks", [])
             if entry.get("taskId") == task_id),
            None,
        )
        if task and task.get("status") in {"COMPLETED", "FAILED"}:
            events_response = requests.get(f"{base_url}/events", timeout=10)
            events_response.raise_for_status()
            events = events_response.json()
            attempts = [
                item for item in events.get("execution_attempts", [])
                if item.get("task_id") == task_id
            ]
            recoveries = [
                item for item in events.get("recovery_events", [])
                if item.get("task_id") == task_id
            ]
            return task, attempts, recoveries
        time.sleep(0.1)
    raise TimeoutError(f"Task {task_id} did not finish within {timeout}s")


def wait_node_baseline(base_url, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = requests.get(f"{base_url}/state", timeout=10)
        response.raise_for_status()
        node = next(
            (item for item in response.json().get("nodes", [])
             if item.get("nodeId") == TARGET_NODE),
            None,
        )
        if node and node.get("isAvailable") and node.get("riskCategory") != "CRITICAL" \
                and float(node.get("cpuPercent") or 0) < 75 \
                and int(node.get("activeTasks") or 0) == 0:
            return node
        time.sleep(0.5)
    raise TimeoutError(
        f"{TARGET_NODE} did not return to a usable baseline within {timeout}s"
    )


def make_stress_process(docker, kind, duration_seconds):
    if kind == "cpu":
        code = f"""import time
end = time.monotonic() + {duration_seconds}
x = 1
print('FAULT_READY', flush=True)
while time.monotonic() < end:
    x = (x * 1664525 + 1013904223) & 0xffffffff
print('FAULT_END', time.time(), flush=True)
"""
    else:
        code = f"""import time
n = 256 * 1024 * 1024
b = bytearray(n)
for offset in range(0, n, 4096):
    b[offset] = 1
print('FAULT_READY', flush=True)
time.sleep({duration_seconds})
print('FAULT_END', time.time(), flush=True)
"""
    return subprocess.Popen(
        [docker, "exec", TARGET_CONTAINER, "python", "-u", "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def run_os_fault(base_url, docker, image_b64, fault_type):
    wait_node_baseline(base_url)
    baseline = docker_stats(docker, TARGET_CONTAINER)
    fault_start_iso = datetime.now(timezone.utc).isoformat()
    task_id = f"os-fault-{fault_type}-{uuid.uuid4().hex[:12]}"
    submission_started = None
    submitted = None
    proc = make_stress_process(docker, fault_type, FAULT_DURATION_SECONDS)
    try:
        ready = proc.stdout.readline().strip()
        if ready != "FAULT_READY":
            stderr = proc.stderr.read()
            raise RuntimeError(f"OS stress process did not become ready: {stderr}")
        fault_time = time.time()
        detection_time = None
        during = None
        threshold = (
            baseline["memory_used_bytes"] + 128 * 1024 * 1024
            if fault_type == "ram" else None
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            during = docker_stats(docker, TARGET_CONTAINER)
            if fault_type == "cpu" and during["cpu_percent"] >= max(5.0, baseline["cpu_percent"] + 5.0):
                detection_time = time.time()
                break
            if fault_type == "ram" and during["memory_used_bytes"] >= threshold:
                detection_time = time.time()
                break
            time.sleep(0.1)
        if detection_time is None:
            raise RuntimeError(
                f"Docker stats did not confirm actual {fault_type} pressure: "
                f"baseline={baseline}, during={during}"
            )

        # Submit only after Docker stats confirm the injection is active. This
        # ensures even short inference attempts overlap the measured pressure.
        submission_started = time.time()
        submitted = requests.post(
            f"{base_url}/tasks/submit",
            json={
                "task_id": task_id,
                "deadline_ms": 60000.0,
                "min_accuracy_pct": 60.0,
                "model_id": MODEL_ID,
                "image_base64": image_b64,
                "ground_truth_label": "Samoyed",
                "algorithm": "PROPOSED_RISK_AWARE",
                "assigned_node_id": TARGET_NODE,
            },
            timeout=20,
        )
        submitted.raise_for_status()

        task, attempts, recoveries = wait_task(base_url, task_id)
        fault_end_time = time.time()
        if proc.poll() is None:
            stdout, stderr = proc.communicate(
                timeout=max(1, FAULT_DURATION_SECONDS)
            )
        else:
            stdout, stderr = proc.communicate(timeout=5)
        fault_end_time = None
        for line in stdout.splitlines():
            if line.startswith("FAULT_END "):
                fault_end_time = float(line.split()[1])
        if proc.returncode != 0 or fault_end_time is None:
            raise RuntimeError(
                f"OS pressure process ended without a clean marker: "
                f"rc={proc.returncode} stderr={stderr.strip()} stdout={stdout!r}"
            )
        accepted = [item for item in attempts if item.get("accepted")]
        source_attempts = [item for item in attempts if item.get("node_id") == TARGET_NODE]
        overlapping = [
            item for item in source_attempts
            if item.get("started_at") is not None
            and item.get("result_received_at") is not None
            and max(item["started_at"], fault_time)
            < min(item["result_received_at"], fault_end_time)
        ]
        valid_actual = any(
            item.get("inference_source") == "actual_neural_network"
            for item in accepted
        )
        recovery = next((item for item in recoveries if item.get("success")), None)
        success = bool(
            task.get("status") == "COMPLETED"
            and valid_actual
            and overlapping
        )
        return {
            "fault_type": fault_type,
            "status": "PASS" if success else "FAIL",
            "injection_method": (
                "CPU-bound Python process inside target container"
                if fault_type == "cpu"
                else "256 MiB touched allocation held inside target container"
            ),
            "fault_injection_requested_at": fault_start_iso,
            "fault_injection_confirmed_at": fault_time,
            "fault_detection_time": detection_time,
            "fault_cleared_at": fault_end_time,
            "detection_source": "Docker Engine per-container stats",
            "container": TARGET_CONTAINER,
            "container_stats_before": baseline,
            "container_stats_during": during,
            "task_id": task_id,
            "task_status": task.get("status"),
            "task_decision": submitted.json().get("decision"),
            "execution_attempts": attempts,
            "fault_overlapped_actual_inference": bool(overlapping),
            "accepted_actual_inference": valid_actual,
            "recovery_event": recovery,
            "recovery_time_ms": (
                recovery.get("recovery_time_ms") if recovery else None
            ),
            "decision_time": submitted.json().get("decision", {}).get("timestamp"),
            "task_submit_started_at": submission_started,
            "task_started_at": (
                overlapping[0].get("started_at") if overlapping else None
            ),
            "first_valid_result_time": (
                overlapping[0].get("result_received_at") if overlapping else None
            ),
            "limitations": (
                "This measures actual container CPU/RAM pressure and task overlap. "
                "Fault detection timestamp is from Docker stats, not a trained risk model."
            ),
        }
    finally:
        if proc.poll() is None:
            try:
                proc.wait(timeout=FAULT_DURATION_SECONDS + 2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def qdisc_command(docker, action):
    return docker_command(
        docker, "exec", TARGET_CONTAINER, "sh", "-lc", action,
        timeout=20, check=False,
    )


def run_network_fault(base_url, docker, image_b64):
    wait_node_baseline(base_url)
    qdisc_before = qdisc_command(docker, "tc qdisc show dev eth0")
    if qdisc_before.returncode != 0:
        return {
            "fault_type": "network_latency_packet_loss",
            "status": "BLOCKED",
            "error": qdisc_before.stderr.strip(),
        }
    current_qdiscs = [line for line in qdisc_before.stdout.splitlines() if line.strip()]
    if not current_qdiscs or any("qdisc noqueue" not in line for line in current_qdiscs):
        return {
            "fault_type": "network_latency_packet_loss",
            "status": "BLOCKED",
            "qdisc_before": qdisc_before.stdout.strip(),
            "reason": "An existing non-default qdisc is present; it will not be replaced.",
        }

    task_id = f"os-fault-network-{uuid.uuid4().hex[:12]}"
    submission_started = time.time()
    submitted = requests.post(
        f"{base_url}/tasks/submit",
        json={
            "task_id": task_id,
            "deadline_ms": 60000.0,
            "min_accuracy_pct": 60.0,
            "model_id": MODEL_ID,
            "image_base64": image_b64,
            "ground_truth_label": "Samoyed",
            "algorithm": "PROPOSED_RISK_AWARE",
            "assigned_node_id": TARGET_NODE,
        },
        timeout=20,
    )
    submitted.raise_for_status()
    applied = False
    fault_time = None
    fault_end_time = None
    qdisc_during = None
    qdisc_after = None
    try:
        result = qdisc_command(
            docker,
            "tc qdisc replace dev eth0 root netem delay 250ms 50ms distribution normal loss 3%",
        )
        if result.returncode:
            raise RuntimeError(f"tc netem apply failed: {result.stderr.strip()}")
        applied = True
        fault_time = time.time()
        task, attempts, recoveries = wait_task(base_url, task_id)
        fault_end_time = time.time()
        stats = qdisc_command(docker, "tc -s qdisc show dev eth0")
        qdisc_during = stats.stdout.strip() if stats.returncode == 0 else stats.stderr.strip()
    finally:
        if applied:
            delete_result = qdisc_command(docker, "tc qdisc del dev eth0 root")
            fault_end_time = time.time()
            after_result = qdisc_command(docker, "tc qdisc show dev eth0")
            qdisc_after = after_result.stdout.strip() if after_result.returncode == 0 else after_result.stderr.strip()
            if delete_result.returncode:
                qdisc_after = f"cleanup error: {delete_result.stderr.strip()}; state={qdisc_after}"

    source_attempts = [item for item in attempts if item.get("node_id") == TARGET_NODE]
    overlapping = [
        item for item in source_attempts
        if item.get("started_at") is not None
        and item.get("result_received_at") is not None
        and max(item["started_at"], fault_time) < min(item["result_received_at"], fault_end_time)
    ]
    accepted_actual = any(
        item.get("accepted") and item.get("inference_source") == "actual_neural_network"
        for item in attempts
    )
    recovery = next((item for item in recoveries if item.get("success")), None)
    clean = qdisc_after is not None and "netem" not in qdisc_after and "cleanup error" not in qdisc_after
    success = bool(task.get("status") == "COMPLETED" and accepted_actual and overlapping and clean)
    return {
        "fault_type": "network_latency_packet_loss",
        "status": "PASS" if success else "FAIL",
        "injection_method": "Linux tc netem egress delay 250ms +/- 50ms and random packet loss 3% on edge-node-1 eth0",
        "qdisc_before": qdisc_before.stdout.strip(),
        "qdisc_during": qdisc_during,
        "qdisc_after": qdisc_after,
        "fault_injection_confirmed_at": fault_time,
        "fault_cleared_at": fault_end_time,
        "task_id": task_id,
        "task_status": task.get("status"),
        "task_decision": submitted.json().get("decision"),
        "execution_attempts": attempts,
        "fault_overlapped_actual_inference": bool(overlapping),
        "accepted_actual_inference": accepted_actual,
        "recovery_event": recovery,
        "fault_detection_time": recovery.get("detection_time") if recovery else None,
        "recovery_time_ms": recovery.get("recovery_time_ms") if recovery else None,
        "decision_time": submitted.json().get("decision", {}).get("timestamp"),
        "task_submit_started_at": submission_started,
        "task_started_at": overlapping[0].get("started_at") if overlapping else None,
        "first_valid_result_time": overlapping[0].get("result_received_at") if overlapping else None,
        "limitations": "OS-level shaping and qdisc counters on one container in a shared Docker host.",
    }


def network_capability(docker):
    tc = docker_command(
        docker, "exec", TARGET_CONTAINER, "sh", "-lc", "command -v tc",
        check=False,
    )
    inspect = docker_command(
        docker, "inspect", "--format", "{{json .HostConfig.CapAdd}}", TARGET_CONTAINER,
    )
    cap_add = inspect.stdout.strip()
    supported = tc.returncode == 0 and "NET_ADMIN" in cap_add.upper()
    return {
        "status": "NOT RUN" if not supported else "SUPPORTED",
        "tc_path": tc.stdout.strip() if tc.returncode == 0 else None,
        "docker_cap_add": cap_add,
        "reason": None if supported else (
            "Target agent container has no tc executable and no NET_ADMIN capability; "
            "no application-level telemetry override was used as a substitute."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--docker", default=shutil.which("docker") or "docker.exe")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    health = requests.get(f"{args.api.rstrip('/')}/health", timeout=10)
    health.raise_for_status()
    with open(IMAGE_PATH, "rb") as handle:
        image_b64 = base64.b64encode(handle.read()).decode("ascii")

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"platform": os.name},
        "target_node": TARGET_NODE,
        "scenarios": [],
        "network_latency_packet_loss": network_capability(args.docker),
        "container_termination": {"status": "NOT RUN", "evidence": None},
    }
    stop_reports = sorted(glob.glob(os.path.join(
        args.output_dir, "container_termination", "live-*.json"
    )))
    if stop_reports:
        with open(stop_reports[-1], encoding="utf-8") as handle:
            stop_report = json.load(handle)
        migrate_passed = bool(stop_report.get("tests", {}).get("MIGRATE", {}).get("passed"))
        report["container_termination"] = {
            "status": "PASS" if migrate_passed else "FAIL",
            "evidence": os.path.relpath(stop_reports[-1], args.output_dir),
            "recovery_event": stop_report.get("tests", {}).get("MIGRATE", {}).get("primary_recovery_event"),
        }
    for fault_type in ("cpu", "ram"):
        try:
            report["scenarios"].append(
                run_os_fault(args.api.rstrip("/"), args.docker, image_b64, fault_type)
            )
        except Exception as exc:
            report["scenarios"].append({
                "fault_type": fault_type,
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
            })

    if report["network_latency_packet_loss"]["status"] == "SUPPORTED":
        try:
            network_result = run_network_fault(args.api.rstrip("/"), args.docker, image_b64)
        except Exception as exc:
            network_result = {
                "fault_type": "network_latency_packet_loss",
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
            }
        report["network_latency_packet_loss"] = network_result
        report["scenarios"].append(network_result)
    else:
        report["network_latency_packet_loss"]["status"] = "NOT RUN"

    report["status"] = (
        "PASS" if all(item["status"] == "PASS" for item in report["scenarios"])
        and report["network_latency_packet_loss"]["status"] == "PASS"
        else "PARTIAL"
    )
    report_path = os.path.join(args.output_dir, "os_fault_injection_validation.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(os.path.join(args.output_dir, "os_fault_injection_events.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for item in report["scenarios"]:
            attempt = next(
                (value for value in item.get("execution_attempts", [])
                 if value.get("node_id") == TARGET_NODE),
                {},
            )
            recovery = item.get("recovery_event") or {}
            writer.writerow({
                "fault_type": item.get("fault_type"),
                "fault_time": item.get("fault_injection_confirmed_at"),
                "fault_end_time": item.get("fault_cleared_at"),
                "detection_time": item.get("fault_detection_time"),
                "decision_time": item.get("decision_time"),
                "task_id": item.get("task_id"),
                "execution_attempt_id": attempt.get("execution_attempt_id"),
                "task_started_at": attempt.get("started_at"),
                "first_valid_result_time": attempt.get("result_received_at"),
                "recovery_action": recovery.get("recovery_action"),
                "source_node_id": recovery.get("source_node_id"),
                "target_node_id": recovery.get("target_node_id"),
                "recovery_time_ms": recovery.get("recovery_time_ms"),
                "inference_source": attempt.get("inference_source"),
                "device_type": attempt.get("device_type"),
                "success": item.get("status") == "PASS",
                "cpu_before": item.get("container_stats_before", {}).get("cpu_percent"),
                "cpu_during": item.get("container_stats_during", {}).get("cpu_percent"),
                "memory_before": item.get("container_stats_before", {}).get("memory_used_bytes"),
                "memory_during": item.get("container_stats_during", {}).get("memory_used_bytes"),
            })
    print(json.dumps({
        "status": report["status"],
        "scenarios": [
            {"fault_type": item["fault_type"], "status": item["status"]}
            for item in report["scenarios"]
        ],
        "network": report["network_latency_packet_loss"],
        "report": report_path,
    }, indent=2))


if __name__ == "__main__":
    main()
