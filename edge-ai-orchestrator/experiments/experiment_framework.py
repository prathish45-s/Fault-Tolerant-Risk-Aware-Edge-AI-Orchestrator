"""Controlled, reproducible multi-scenario experiment runner for Edge AI Orchestrator.

Executes real Docker/PyTorch neural-network inference across:
- 5 scenarios (S1: Normal, S2: OS CPU overload, S3: OS RAM pressure,
               S4: tc netem network degradation, S5: Sudden container stop)
- 4 scheduling algorithms (ROUND_ROBIN, LEAST_LOADED, FIXED_THRESHOLD, PROPOSED_RISK_AWARE)
- Matched scenario/seed blocks with randomized algorithm execution order
- Verified initial state restoration before each run
- Incremental JSONL checkpointing with duplicate-free resume
- Full CSV export and strict integrity validation
"""

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

import psutil
import requests

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
REPO_ROOT = os.path.dirname(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from orchestrator.task_manager.models import SchedulingAlgorithm

SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
ALGORITHMS = ("ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD", "PROPOSED_RISK_AWARE")

COLLECTION = ("DDQN_COLLECT",)
DDQN_PAIR = (SchedulingAlgorithm.PREGAN_PLUS_FROZEN.value, SchedulingAlgorithm.RISK_AWARE_DDQN.value)
SPECIAL_MODES = {"ddqn_train": COLLECTION, "ddqn200": DDQN_PAIR, "preganplus200": DDQN_PAIR}
DDQN_SEEDS = {"ddqn_train": range(1000, 1010), "ddqn200": range(3000, 3020), "preganplus200": range(3000, 3020)}

CONTAINERS_BY_NODE = {
    "edge-node-1": "edge-node-1-low",
    "edge-node-2": "edge-node-2-medium",
    "edge-node-3": "edge-node-3-high",
    "cloud-worker-1": "cloud-worker-1",
}
EDGE_NODES = ("edge-node-1", "edge-node-2", "edge-node-3")
ALL_AGENT_CONTAINERS = tuple(CONTAINERS_BY_NODE.values())
TEST_MANIFEST_PATH = os.path.join(
    PROJECT_ROOT, "experiments", "results", "dataset_evaluation", "test_manifest.csv"
)

RUN_COLUMNS = [
    "run_id",
    "seed",
    "scenario",
    "algorithm",
    "task_count",
    "completed_tasks",
    "failed_tasks",
    "mean_latency_ms",
    "median_latency_ms",
    "p95_latency_ms",
    "throughput_tasks_per_sec",
    "completion_rate_pct",
    "sla_violation_rate_pct",
    "recovery_time_ms",
    "recovery_success_rate_pct",
    "cpu_utilization_pct",
    "memory_usage_mb",
    "replication_overhead_ms",
    "actual_inference_count",
    # Additional measured research variables
    "paired_block_id",
    "run_order",
    "run_duration_seconds",
    "mean_inference_latency_ms",
    "mean_accuracy_pct",
    "sla_violations",
    "sla_success_rate_pct",
    "recovery_attempt_count",
    "recovery_success_count",
    "median_recovery_time_ms",
    "migration_count",
    "model_switch_count",
    "replication_count",
    "cloud_fallback_count",
    "max_cpu_utilization_pct",
    "max_memory_usage_mb",
    "mean_ram_util_pct",
    "mean_network_latency_ms",
    "telemetry_sample_count",
    "s5_target_node",
    "initial_state_reset",
    "initial_snapshot_sha256",
    "final_snapshot_sha256",
    "energy_joules",
    "energy_measurement_method",
    "cpu_ram_measurement_source",
]

TASK_COLUMNS = [
    "run_id",
    "seed",
    "scenario",
    "algorithm",
    "task_id",
    "execution_attempt_id",
    "attempt_status",
    "assigned_node",
    "requested_model",
    "selected_model",
    "decision_action",
    "deadline_ms",
    "min_accuracy_pct",
    "inference_ms",
    "network_ms",
    "end_to_end_latency_ms",
    "sample_id",
    "ground_truth_label",
    "predicted_label",
    "accuracy_result",
    "deadline_result",
    "execution_sla_result",
    "completion_status",
    "recovery_attempt",
    "recovery_success",
    "created_at",
    "dispatched_at",
    "started_at",
    "completed_at",
    "result_accepted",
    "inference_source",
    "device_type",
    "checkpoint_sha256",
]

RECOVERY_COLUMNS = [
    "recovery_event_id",
    "run_id",
    "seed",
    "scenario",
    "algorithm",
    "task_id",
    "fault_time",
    "detection_time",
    "decision_time",
    "recovery_execution_start",
    "restoration_time",
    "recovery_action",
    "success",
    "recovery_time_ms",
    "source_node_id",
    "target_node_id",
]


def _default_docker_exe():
    env_exe = os.getenv("DOCKER_EXE")
    if env_exe:
        return env_exe
    win_default = r"C:\Users\prathish\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe"
    if os.path.isfile(win_default):
        return win_default
    return shutil.which("docker") or "docker.exe"


def _file_sha256(path):
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def _write_csv(path, columns, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {k: ("" if row.get(k) is None else row.get(k)) for k in columns}
            writer.writerow(clean)
    os.replace(tmp_path, path)


def _docker(docker_exe, *args, timeout=30, check=True):
    result = subprocess.run(
        [docker_exe, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"docker {' '.join(args)} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result


def ddqn_manifest(split, tasks=12):
    folder = os.path.dirname(TEST_MANIFEST_PATH)
    paths = {name: os.path.join(folder, name + "_manifest.csv") for name in ("test", "validation")}
    ids = {}
    for name, path in paths.items():
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        ids[name] = {row["sample_id"] for row in rows}
        if len(ids[name]) != len(rows) or any(row["split"] != name for row in rows):
            raise ValueError(f"Invalid {name} manifest")
    if ids["test"] & ids["validation"]:
        raise ValueError("Training and evaluation samples overlap")
    samples = _load_test_manifest(paths[split])
    if len(samples) != len(ids[split]) or len(samples) < tasks:
        raise ValueError(f"Restore all {split} images before benchmarking")
    return samples


def _load_test_manifest(manifest_path=TEST_MANIFEST_PATH):
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Test dataset manifest not found: {manifest_path}")
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    samples = []
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            abs_path = os.path.abspath(os.path.join(manifest_dir, row["image_path"].replace(chr(92), os.sep)))
            if os.path.isfile(abs_path):
                samples.append({
                    "sample_id": row["sample_id"],
                    "image_path": abs_path,
                    "ground_truth_label": row["ground_truth_label"],
                })
    if not samples:
        raise RuntimeError(f"No valid images found in {manifest_path}")
    return samples


class ImageCache:
    """In-memory base64 cache so matched algorithms get identical image payloads fast."""

    def __init__(self):
        self._b64 = {}

    def get_b64(self, image_path):
        if image_path not in self._b64:
            with open(image_path, "rb") as handle:
                self._b64[image_path] = base64.b64encode(handle.read()).decode("ascii")
        return self._b64[image_path]


def _build_block_workload(samples, image_cache, scenario_id, seed, tasks_per_run):
    """Build deterministic controlled workload shared by all 4 algorithms in a block."""
    scenario_idx = SCENARIOS.index(scenario_id) + 1
    rng = random.Random(seed * 10007 + scenario_idx * 97)
    chosen = rng.sample(samples, min(tasks_per_run, len(samples)))
    if len(chosen) < tasks_per_run:
        chosen = [rng.choice(samples) for _ in range(tasks_per_run)]

    workload = []
    for idx in range(tasks_per_run):
        sample = chosen[idx]
        deadline_ms = rng.choice((350.0, 600.0, 1000.0))
        min_accuracy_pct = rng.choice((75.0, 85.0))
        requested_model = rng.choice(("mobilenet_v3_small", "resnet18"))
        workload.append({
            "task_index": idx,
            "sample_id": sample["sample_id"],
            "ground_truth_label": sample["ground_truth_label"],
            "image_base64": image_cache.get_b64(sample["image_path"]),
            "deadline_ms": deadline_ms,
            "min_accuracy_pct": min_accuracy_pct,
            "model_id": requested_model,
        })
    return workload


def _capture_snapshot(session, base_url, docker_exe, include_docker_stats=False):
    state = session.get(f"{base_url}/state", timeout=10).json()
    nodes = {n["nodeId"]: n for n in state.get("nodes", [])}
    if state.get("cloudWorker"):
        nodes[state["cloudWorker"]["nodeId"]] = state["cloudWorker"]

    engine_stats = {}
    if include_docker_stats:
        res = _docker(
            docker_exe,
            "stats",
            "--no-stream",
            "--format",
            "{{.Name}},{{.CPUPerc}},{{.MemUsage}}",
            *ALL_AGENT_CONTAINERS,
            timeout=25,
        )
        by_container = {}
        for line in res.stdout.strip().splitlines():
            parts = line.split(",", 2)
            if len(parts) == 3:
                cname, cpu_txt, mem_txt = parts
                by_container[cname.strip()] = {
                    "cpu_percent": float(cpu_txt.strip().rstrip("%")),
                    "memory_usage": mem_txt.strip(),
                }
        for node_id, cname in CONTAINERS_BY_NODE.items():
            if cname in by_container:
                engine_stats[node_id] = by_container[cname]

    return {
        "captured_at_epoch": time.time(),
        "api_nodes": nodes,
        "docker_engine_stats": engine_stats,
    }


def _cleanup_os_faults(docker_exe):
    """Ensure no lingering CPU/RAM stress processes or netem qdisc remain on edge-node-1."""
    clean_py = (
        "import glob, os, signal, subprocess\n"
        "for p in glob.glob('/proc/[0-9]*/cmdline'):\n"
        "    try:\n"
        "        cmd = open(p, 'rb').read().decode('utf-8', 'ignore')\n"
        "        if 'EDGE_HARNESS_FAULT' in cmd:\n"
        "            pid = int(p.split('/')[2])\n"
        "            if pid != os.getpid():\n"
        "                os.kill(pid, signal.SIGKILL)\n"
        "    except Exception:\n"
        "        pass\n"
        "subprocess.run(['tc', 'qdisc', 'del', 'dev', 'eth0', 'root'], capture_output=True, check=False)\n"
    )
    _docker(
        docker_exe,
        "exec",
        "edge-node-1-low",
        "python",
        "-c",
        clean_py,
        timeout=15,
        check=False,
    )


def _ensure_all_containers_running(docker_exe):
    res = _docker(
        docker_exe,
        "inspect",
        "--format",
        "{{.Name}}|{{.State.Running}}",
        "edge-ai-orchestrator",
        *ALL_AGENT_CONTAINERS,
        timeout=20,
    )
    stopped = []
    for line in res.stdout.strip().splitlines():
        if "|" in line:
            name, running = line.split("|", 1)
            if running.strip().lower() != "true":
                stopped.append(name.strip().lstrip("/"))
    if stopped:
        _docker(docker_exe, "start", *stopped, timeout=60)
        time.sleep(2.5)


def restore_initial_state(
    session,
    base_url,
    docker_exe,
    timeout=90.0,
    cleanup_os=True,
    check_containers=True,
    include_docker_stats=False,
):
    """Restore clean orchestrator and container baseline before each algorithm run."""
    if check_containers:
        _ensure_all_containers_running(docker_exe)
    if cleanup_os:
        _cleanup_os_faults(docker_exe)

    reset_resp = session.post(
        f"{base_url}/admin/reset",
        json={"reset_db": True},
        timeout=15,
    )
    reset_resp.raise_for_status()
    reset_at = time.time()

    deadline = time.monotonic() + timeout
    last_state = None
    fallback_checked = check_containers
    while time.monotonic() < deadline:
        try:
            state = session.get(f"{base_url}/state", timeout=8).json()
            last_state = state
            nodes = list(state.get("nodes", []))
            if state.get("cloudWorker"):
                nodes.append(state["cloudWorker"])
            if len(nodes) >= 4 and all(
                node.get("isAvailable")
                and float(node.get("lastHeartbeat") or 0.0) > reset_at
                and int(node.get("activeTasks") or 0) == 0
                and int(node.get("queueLength") or 0) == 0
                and int(node.get("consecutiveFailures") or 0) == 0
                and node.get("injectedFault") is None
                and float(node.get("cpuPercent") or 0.0) < 60.0
                and float(node.get("ramPercent") or 0.0) < 75.0
                and float(node.get("networkLatencyMs") or 0.0) < 180.0
                and "cgroup" in str(node.get("telemetrySource") or "")
                for node in nodes
            ):
                snapshot = _capture_snapshot(
                    session, base_url, docker_exe, include_docker_stats=include_docker_stats
                )
                return snapshot
        except (requests.RequestException, RuntimeError, ValueError):
            pass
        if not fallback_checked and (time.time() - reset_at) > 3.0:
            _ensure_all_containers_running(docker_exe)
            fallback_checked = True
        time.sleep(0.1)
    raise TimeoutError(f"Cluster did not settle into baseline within {timeout}s: {last_state}")


class FaultController:
    """Manages real OS/container faults for S2-S5 with guaranteed cleanup."""

    def __init__(self, session, base_url, docker_exe):
        self.session = session
        self.base_url = base_url
        self.docker_exe = docker_exe
        self.proc = None
        self.os_fault_injected = False
        self.netem_applied = False
        self.stopped_container = None

    def inject_pre_fault(self, scenario_id, timeout=20.0):
        if scenario_id == "S1" or scenario_id == "S5":
            return None

        self.os_fault_injected = True
        if scenario_id == "S2":
            # Real CPU-bound worker inside 1-CPU edge-node-1-low (self-expiring safety bound)
            code = (
                "import time\n"
                "# EDGE_HARNESS_FAULT\n"
                "end = time.monotonic() + 180.0\n"
                "x = 1\n"
                "while time.monotonic() < end:\n"
                "    x = (x * 1664525 + 1013904223) & 0xffffffff\n"
            )
            self.proc = subprocess.Popen(
                [self.docker_exe, "exec", "edge-node-1-low", "python", "-u", "-c", code],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                state = self.session.get(f"{self.base_url}/state", timeout=8).json()
                node1 = next(
                    (n for n in state.get("nodes", []) if n["nodeId"] == "edge-node-1"),
                    None,
                )
                if node1 and float(node1.get("cpuPercent") or 0.0) >= 82.0:
                    return time.time()
                time.sleep(0.1)
            raise RuntimeError("S2 real CPU stress did not push edge-node-1 cpuPercent >= 82%")

        if scenario_id == "S3":
            # Dynamic touched allocation targeting ~88% of container cgroup memory.max
            code = (
                "import time, sys\n"
                "# EDGE_HARNESS_FAULT\n"
                "cur = int(open('/sys/fs/cgroup/memory.current').read().strip())\n"
                "lim = int(open('/sys/fs/cgroup/memory.max').read().strip())\n"
                "target = int(0.885 * lim)\n"
                "alloc_bytes = max(64 * 1024 * 1024, min(target - cur, lim - cur - 180 * 1024 * 1024))\n"
                "buf = bytearray(alloc_bytes)\n"
                "for off in range(0, alloc_bytes, 4096):\n"
                "    buf[off] = 1\n"
                "print('RAM_READY', flush=True)\n"
                "time.sleep(180)\n"
            )
            self.proc = subprocess.Popen(
                [self.docker_exe, "exec", "edge-node-1-low", "python", "-u", "-c", code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ready = self.proc.stdout.readline().strip()
            if ready != "RAM_READY":
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"S3 RAM stress failed to initialize: {err}")
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                state = self.session.get(f"{self.base_url}/state", timeout=8).json()
                node1 = next(
                    (n for n in state.get("nodes", []) if n["nodeId"] == "edge-node-1"),
                    None,
                )
                if node1 and float(node1.get("ramPercent") or 0.0) >= 85.0:
                    return time.time()
                time.sleep(0.1)
            raise RuntimeError("S3 real RAM pressure did not reach edge-node-1 ramPercent >= 85%")

        if scenario_id == "S4":
            _docker(
                self.docker_exe,
                "exec",
                "edge-node-1-low",
                "sh",
                "-lc",
                "tc qdisc replace dev eth0 root netem delay 350ms 50ms distribution normal loss 3%",
                timeout=15,
            )
            self.netem_applied = True
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                state = self.session.get(f"{self.base_url}/state", timeout=8).json()
                node1 = next(
                    (n for n in state.get("nodes", []) if n["nodeId"] == "edge-node-1"),
                    None,
                )
                if node1 and float(node1.get("networkLatencyMs") or 0.0) >= 250.0:
                    return time.time()
                time.sleep(0.1)
            raise RuntimeError("S4 tc netem delay was not observed in edge-node-1 telemetry")

        return None

    def inject_sudden_node_stop(self, target_node):
        container = CONTAINERS_BY_NODE[target_node]
        self.session.post(
            f"{self.base_url}/fault-events/start",
            json={"node_id": target_node, "fault_type": "docker_container_stop"},
            timeout=10,
        ).raise_for_status()
        _docker(self.docker_exe, "stop", "-t", "1", container, timeout=20)
        self.stopped_container = container
        return time.time()

    def cleanup(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

        if self.os_fault_injected:
            _cleanup_os_faults(self.docker_exe)
            self.os_fault_injected = False
        self.netem_applied = False

        if self.stopped_container:
            try:
                _docker(self.docker_exe, "start", self.stopped_container, timeout=45, check=False)
            finally:
                self.stopped_container = None


def _pick_s5_target_node(batch_decisions, state):
    """Select the active edge node carrying tasks for genuine sudden node failure."""
    counts = {nid: 0 for nid in EDGE_NODES}
    for task in state.get("tasks", []):
        if task.get("status") in ("SCHEDULED", "RUNNING", "MIGRATING"):
            nid = task.get("assignedNodeId")
            if nid in counts:
                counts[nid] += 1
    if max(counts.values()) == 0:
        for dec in batch_decisions:
            nid = dec.get("target_node_id")
            if nid in counts:
                counts[nid] += 1
    # Pick node with highest task load; deterministic tie-break on node order
    return max(EDGE_NODES, key=lambda nid: (counts[nid], -EDGE_NODES.index(nid)))


def _execute_single_run(
    session,
    base_url,
    docker_exe,
    scenario_id,
    seed,
    algorithm,
    run_order,
    workload,
    cleanup_os=True,
    check_containers=True,
    include_docker_stats=False,
    fixed_s5_target=None,
    record_telemetry=False,
):
    run_id = f"{scenario_id}-seed-{seed:02d}-{algorithm}-{uuid.uuid4().hex[:8]}"
    paired_block_id = f"{scenario_id}-seed-{seed:02d}"
    initial_snapshot = restore_initial_state(
        session,
        base_url,
        docker_exe,
        cleanup_os=cleanup_os,
        check_containers=check_containers,
        include_docker_stats=include_docker_stats,
    )
    initial_snapshot_sha256 = hashlib.sha256(
        json.dumps(initial_snapshot, sort_keys=True).encode("utf-8")
    ).hexdigest()

    fault_ctrl = FaultController(session, base_url, docker_exe)
    telemetry_samples = []
    raw_telemetry_samples = []
    stop_sampling = threading.Event()
    s5_target_node = None

    def _sample_telemetry():
        sample_sess = requests.Session()
        while not stop_sampling.is_set():
            try:
                st = sample_sess.get(f"{base_url}/state", timeout=5).json()
                for n in st.get("nodes", []):
                    if record_telemetry:
                        raw_telemetry_samples.append({
                            "node_id": n["nodeId"],
                            "heartbeat_timestamp": n.get("timestamp"),
                            "sampled_at": time.time(),
                            "available": n.get("isAvailable"),
                            "telemetry_source": n.get("telemetrySource"),
                            "network_measurement_source": n.get("networkMeasurementSource"),
                            "disk_io_bytes": n.get("diskIoBytes"),
                            "active_tasks": n.get("activeTasks"),
                            "queue_length": n.get("queueLength"),
                            "cpu_percent": n.get("cpuPercent"),
                            "ram_used_mb": n.get("ramUsedMb"),
                            "ram_percent": n.get("ramPercent"),
                            "network_latency_ms": n.get("networkLatencyMs"),
                        })
                    if n.get("isAvailable") and "cgroup" in str(n.get("telemetrySource") or ""):
                        telemetry_samples.append({
                            "node_id": n["nodeId"],
                            "cpu_percent": float(n.get("cpuPercent") or 0.0),
                            "ram_used_mb": float(n.get("ramUsedMb") or 0.0),
                            "ram_percent": float(n.get("ramPercent") or 0.0),
                            "network_latency_ms": float(n.get("networkLatencyMs") or 0.0),
                        })
            except Exception:
                pass
            stop_sampling.wait(0.25)

    sampler_thread = threading.Thread(target=_sample_telemetry, daemon=True)
    run_started = time.perf_counter()
    try:
        if scenario_id in ("S2", "S3", "S4"):
            fault_ctrl.inject_pre_fault(scenario_id)

        sampler_thread.start()
        submitted_meta = {}
        task_ids = []
        batch_decisions = []

        split_idx = 4 if scenario_id == "S5" else len(workload)
        for item in workload[:split_idx]:
            tid = f"{run_id}-task-{item['task_index']:02d}"
            resp = session.post(
                f"{base_url}/tasks/submit",
                json={
                    "task_id": tid,
                    "deadline_ms": item["deadline_ms"],
                    "min_accuracy_pct": item["min_accuracy_pct"],
                    "model_id": item["model_id"],
                    "image_base64": item["image_base64"],
                    "ground_truth_label": item["ground_truth_label"],
                    "algorithm": algorithm,
                },
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()
            actual_algorithm = payload["task"]["algorithm"]
            if actual_algorithm != algorithm:
                raise RuntimeError(f"Task {tid} requested {algorithm} but the API ran {actual_algorithm}")
            task_ids.append(tid)
            batch_decisions.append(payload["decision"])
            submitted_meta[tid] = {
                "sample_id": item["sample_id"],
                "ground_truth_label": item["ground_truth_label"],
                "requested_model": item["model_id"],
                "deadline_ms": item["deadline_ms"],
                "min_accuracy_pct": item["min_accuracy_pct"],
                "decision": payload["decision"],
            }
            if scenario_id != "S5":
                time.sleep(0.01)

        if scenario_id == "S5":
            s5_target_node = fixed_s5_target
            if s5_target_node is None:
                state_now = session.get(f"{base_url}/state", timeout=8).json()
                s5_target_node = _pick_s5_target_node(batch_decisions, state_now)
            fault_ctrl.inject_sudden_node_stop(s5_target_node)

            for item in workload[split_idx:]:
                tid = f"{run_id}-task-{item['task_index']:02d}"
                resp = session.post(
                    f"{base_url}/tasks/submit",
                    json={
                        "task_id": tid,
                        "deadline_ms": item["deadline_ms"],
                        "min_accuracy_pct": item["min_accuracy_pct"],
                        "model_id": item["model_id"],
                        "image_base64": item["image_base64"],
                        "ground_truth_label": item["ground_truth_label"],
                        "algorithm": algorithm,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                payload = resp.json()
                actual_algorithm = payload["task"]["algorithm"]
                if actual_algorithm != algorithm:
                    raise RuntimeError(f"Task {tid} requested {algorithm} but the API ran {actual_algorithm}")
                task_ids.append(tid)
                submitted_meta[tid] = {
                    "sample_id": item["sample_id"],
                    "ground_truth_label": item["ground_truth_label"],
                    "requested_model": item["model_id"],
                    "deadline_ms": item["deadline_ms"],
                    "min_accuracy_pct": item["min_accuracy_pct"],
                    "decision": payload["decision"],
                }
                time.sleep(0.05)

        # Wait for all tasks to reach terminal state
        wait_deadline = time.monotonic() + 180.0
        final_tasks_map = {}
        while time.monotonic() < wait_deadline:
            st = session.get(f"{base_url}/state", timeout=10).json()
            for t in st.get("tasks", []):
                if t["taskId"] in submitted_meta and t["status"] in ("COMPLETED", "FAILED"):
                    final_tasks_map[t["taskId"]] = t
            if len(final_tasks_map) == len(task_ids):
                break
            time.sleep(0.05)
        if len(final_tasks_map) != len(task_ids):
            missing = [tid for tid in task_ids if tid not in final_tasks_map]
            raise TimeoutError(f"Tasks did not finish for {run_id}: {missing}")

        run_duration_seconds = max(time.perf_counter() - run_started, 1e-9)
        stop_sampling.set()
        sampler_thread.join(timeout=2.0)

        events = session.get(f"{base_url}/events", timeout=10).json()
        final_snapshot = _capture_snapshot(
            session, base_url, docker_exe, include_docker_stats=include_docker_stats
        )
        final_snapshot_sha256 = hashlib.sha256(
            json.dumps(final_snapshot, sort_keys=True).encode("utf-8")
        ).hexdigest()
    finally:
        stop_sampling.set()
        fault_ctrl.cleanup()

    task_id_set = set(task_ids)
    attempts_by_task = {}
    for attempt in events.get("execution_attempts", []):
        if attempt.get("task_id") in task_id_set:
            attempts_by_task.setdefault(attempt["task_id"], []).append(attempt)

    task_rows = []
    for tid in task_ids:
        task = final_tasks_map[tid]
        meta = submitted_meta[tid]
        attempts = attempts_by_task.get(tid, [])
        if task["status"] == "COMPLETED":
            accepted_actual = [
                a for a in attempts
                if a.get("accepted") is True
                and a.get("inference_source") == "actual_neural_network"
            ]
            if not accepted_actual:
                raise AssertionError(f"Completed task {tid} lacks accepted actual inference")

        e2e_ms = (
            (task["completedAt"] - task["createdAt"]) * 1000.0
            if task.get("completedAt") is not None else None
        )
        e2e_sla_met = (
            task["status"] == "COMPLETED"
            and e2e_ms is not None
            and e2e_ms <= meta["deadline_ms"]
        )
        exec_sla_met = (
            task["status"] == "COMPLETED"
            and not task.get("slaViolated", False)
        )

        if not attempts:
            task_rows.append({
                "run_id": run_id,
                "seed": seed,
                "scenario": scenario_id,
                "algorithm": algorithm,
                "task_id": tid,
                "execution_attempt_id": f"no-attempt-{tid}",
                "attempt_status": "NOT_DISPATCHED",
                "assigned_node": task.get("assignedNodeId"),
                "requested_model": meta["requested_model"],
                "selected_model": task.get("modelId"),
                "decision_action": meta["decision"]["action"],
                "deadline_ms": meta["deadline_ms"],
                "min_accuracy_pct": meta["min_accuracy_pct"],
                "inference_ms": None,
                "network_ms": None,
                "end_to_end_latency_ms": e2e_ms,
                "sample_id": meta["sample_id"],
                "ground_truth_label": meta["ground_truth_label"],
                "predicted_label": None,
                "accuracy_result": None,
                "deadline_result": "SLA_MET" if e2e_sla_met else "DEADLINE_VIOLATED",
                "execution_sla_result": "SLA_MET" if exec_sla_met else "DEADLINE_VIOLATED",
                "completion_status": task["status"],
                "recovery_attempt": int(task.get("retryCount", 0)) > 0,
                "recovery_success": False,
                "created_at": task.get("createdAt"),
                "dispatched_at": None,
                "started_at": None,
                "completed_at": task.get("completedAt"),
                "result_accepted": False,
                "inference_source": None,
                "device_type": None,
                "checkpoint_sha256": None,
            })
            continue

        for attempt in attempts:
            ended = attempt.get("result_received_at") or attempt.get("completed_at")
            if attempt.get("completed_at") is not None and attempt.get("execution_time_ms") is not None:
                att_status = "COMPLETED"
            elif attempt.get("completed_at") is not None and attempt.get("accepted") is False:
                att_status = "FAILED"
            elif attempt.get("started_at") is not None:
                att_status = "INTERRUPTED"
            else:
                att_status = "NOT_STARTED"

            task_rows.append({
                "run_id": run_id,
                "seed": seed,
                "scenario": scenario_id,
                "algorithm": algorithm,
                "task_id": tid,
                "execution_attempt_id": attempt["execution_attempt_id"],
                "attempt_status": att_status,
                "assigned_node": attempt.get("node_id"),
                "requested_model": meta["requested_model"],
                "selected_model": attempt.get("model_id"),
                "decision_action": attempt.get("decision_action") or meta["decision"]["action"],
                "deadline_ms": meta["deadline_ms"],
                "min_accuracy_pct": meta["min_accuracy_pct"],
                "inference_ms": attempt.get("execution_time_ms"),
                "network_ms": attempt.get("network_latency_ms"),
                "end_to_end_latency_ms": e2e_ms,
                "sample_id": meta["sample_id"],
                "ground_truth_label": attempt.get("ground_truth_label") or meta["ground_truth_label"],
                "predicted_label": attempt.get("predicted_label"),
                "accuracy_result": (
                    (100.0 if attempt["accuracy_outcome"] else 0.0)
                    if attempt.get("accuracy_outcome") is not None else None
                ),
                "deadline_result": "SLA_MET" if e2e_sla_met else "DEADLINE_VIOLATED",
                "execution_sla_result": "SLA_MET" if exec_sla_met else "DEADLINE_VIOLATED",
                "completion_status": task["status"],
                "recovery_attempt": len(attempts) > 1 or int(task.get("retryCount", 0)) > 0,
                "recovery_success": (
                    task["status"] == "COMPLETED"
                    and (len(attempts) > 1 or int(task.get("retryCount", 0)) > 0)
                    and attempt.get("accepted") is True
                ),
                "created_at": task.get("createdAt"),
                "dispatched_at": attempt.get("dispatched_at"),
                "started_at": attempt.get("started_at"),
                "completed_at": ended,
                "result_accepted": attempt.get("accepted"),
                "inference_source": attempt.get("inference_source"),
                "device_type": attempt.get("device_type"),
                "checkpoint_sha256": attempt.get("checkpoint_sha256"),
            })

    run_recoveries = [
        ev for ev in events.get("recovery_events", [])
        if ev.get("task_id") in task_id_set
    ]
    recovery_rows = []
    for ev in run_recoveries:
        recovery_rows.append({
            "recovery_event_id": ev.get("recovery_event_id") or ev.get("decision_id") or f"rec-{uuid.uuid4().hex[:12]}",
            "run_id": run_id,
            "seed": seed,
            "scenario": scenario_id,
            "algorithm": algorithm,
            "task_id": ev["task_id"],
            "fault_time": ev.get("fault_time"),
            "detection_time": ev.get("detection_time"),
            "decision_time": ev.get("decision_time"),
            "recovery_execution_start": ev.get("recovery_execution_start"),
            "restoration_time": ev.get("first_valid_result_time"),
            "recovery_action": ev.get("recovery_action"),
            "success": bool(ev.get("success")),
            "recovery_time_ms": ev.get("recovery_time_ms"),
            "source_node_id": ev.get("source_node_id"),
            "target_node_id": ev.get("target_node_id"),
        })

    # Compute run-level metrics strictly from collected task, recovery, and cgroup records
    completed_tasks = [final_tasks_map[tid] for tid in task_ids if final_tasks_map[tid]["status"] == "COMPLETED"]
    failed_tasks = [final_tasks_map[tid] for tid in task_ids if final_tasks_map[tid]["status"] == "FAILED"]
    e2e_latencies = [
        (t["completedAt"] - t["createdAt"]) * 1000.0
        for t in completed_tasks if t.get("completedAt") is not None
    ]
    inference_latencies = [
        float(r["inference_ms"]) for r in task_rows
        if r["inference_ms"] is not None
    ]
    accepted_accuracies = [
        float(r["accuracy_result"]) for r in task_rows
        if r["result_accepted"] is True and r["accuracy_result"] is not None
    ]
    actual_inference_count = sum(
        1 for r in task_rows
        if r["inference_source"] == "actual_neural_network" and r["inference_ms"] is not None
    )

    sla_met_count = sum(
        1 for tid in task_ids
        if any(
            r["task_id"] == tid and r["deadline_result"] == "SLA_MET"
            for r in task_rows
        )
    )
    sla_violations = len(task_ids) - sla_met_count
    sla_violation_rate_pct = 100.0 * sla_violations / len(task_ids)
    sla_success_rate_pct = 100.0 * sla_met_count / len(task_ids)

    successful_recoveries = [r for r in recovery_rows if r["success"] is True]
    recovery_times = [
        float(r["recovery_time_ms"]) for r in successful_recoveries
        if r["recovery_time_ms"] is not None
    ]

    actions = [r["decision_action"] for r in task_rows]
    replication_count = sum(1 for a in actions if a == "REPLICATE")
    # Redundant replica overhead = sum of extra execution_ms spent on unaccepted REPLICATE attempts
    redundant_replica_ms = [
        float(r["inference_ms"])
        for r in task_rows
        if r["decision_action"] == "REPLICATE"
        and r["result_accepted"] is False
        and r["inference_ms"] is not None
    ]
    if replication_count > 0 and redundant_replica_ms:
        replication_overhead_ms = sum(redundant_replica_ms)
    elif replication_count > 0:
        replication_overhead_ms = 0.0
    else:
        replication_overhead_ms = None

    cpu_samples = [s["cpu_percent"] for s in telemetry_samples]
    ram_mb_samples = [s["ram_used_mb"] for s in telemetry_samples]
    ram_pct_samples = [s["ram_percent"] for s in telemetry_samples]
    net_samples = [s["network_latency_ms"] for s in telemetry_samples]

    run_row = {
        "run_id": run_id,
        "seed": seed,
        "scenario": scenario_id,
        "algorithm": algorithm,
        "task_count": len(task_ids),
        "completed_tasks": len(completed_tasks),
        "failed_tasks": len(failed_tasks),
        "mean_latency_ms": statistics.fmean(e2e_latencies) if e2e_latencies else None,
        "median_latency_ms": statistics.median(e2e_latencies) if e2e_latencies else None,
        "p95_latency_ms": _percentile(e2e_latencies, 95.0),
        "throughput_tasks_per_sec": len(completed_tasks) / run_duration_seconds,
        "completion_rate_pct": 100.0 * len(completed_tasks) / len(task_ids),
        "sla_violation_rate_pct": sla_violation_rate_pct,
        "recovery_time_ms": statistics.fmean(recovery_times) if recovery_times else None,
        "recovery_success_rate_pct": (
            100.0 * len(successful_recoveries) / len(recovery_rows)
            if recovery_rows else None
        ),
        "cpu_utilization_pct": statistics.fmean(cpu_samples) if cpu_samples else None,
        "memory_usage_mb": statistics.fmean(ram_mb_samples) if ram_mb_samples else None,
        "replication_overhead_ms": replication_overhead_ms,
        "actual_inference_count": actual_inference_count,
        "paired_block_id": paired_block_id,
        "run_order": run_order,
        "run_duration_seconds": run_duration_seconds,
        "mean_inference_latency_ms": (
            statistics.fmean(inference_latencies) if inference_latencies else None
        ),
        "mean_accuracy_pct": (
            statistics.fmean(accepted_accuracies) if accepted_accuracies else None
        ),
        "sla_violations": sla_violations,
        "sla_success_rate_pct": sla_success_rate_pct,
        "recovery_attempt_count": len(recovery_rows),
        "recovery_success_count": len(successful_recoveries),
        "median_recovery_time_ms": (
            statistics.median(recovery_times) if recovery_times else None
        ),
        "migration_count": sum(1 for a in actions if a == "MIGRATE"),
        "model_switch_count": sum(1 for a in actions if a == "SWITCH_MODEL"),
        "replication_count": replication_count,
        "cloud_fallback_count": sum(1 for a in actions if a == "CLOUD_FALLBACK"),
        "max_cpu_utilization_pct": max(cpu_samples) if cpu_samples else None,
        "max_memory_usage_mb": max(ram_mb_samples) if ram_mb_samples else None,
        "mean_ram_util_pct": statistics.fmean(ram_pct_samples) if ram_pct_samples else None,
        "mean_network_latency_ms": statistics.fmean(net_samples) if net_samples else None,
        "telemetry_sample_count": len(telemetry_samples),
        "s5_target_node": s5_target_node,
        "initial_state_reset": True,
        "initial_snapshot_sha256": initial_snapshot_sha256,
        "final_snapshot_sha256": final_snapshot_sha256,
        "energy_joules": None,
        "energy_measurement_method": "not_measured",
        "cpu_ram_measurement_source": "container_cgroup",
    }

    return {
        "run_row": run_row,
        "task_rows": task_rows,
        "recovery_rows": recovery_rows,
        **({"placements": [submitted_meta[t]["decision"] for t in task_ids]}
           if algorithm in COLLECTION + DDQN_PAIR else {}),
        "snapshots": {
            "run_id": run_id,
            "initial": initial_snapshot,
            "final": final_snapshot,
            **({"telemetry_samples": raw_telemetry_samples} if record_telemetry else {}),
        },
    }


def _collect_metadata(base_url, docker_exe, seeds, tasks_per_run, run_rows, algorithms=ALGORITHMS):
    checkpoint_dir = os.path.join(
        PROJECT_ROOT, "experiments", "results", "dataset_evaluation", "checkpoints"
    )
    tracked_files = {
        "experiment_framework": os.path.join(CURRENT_DIR, "experiment_framework.py"),
        "orchestrator_app": os.path.join(PROJECT_ROOT, "orchestrator", "api", "app.py"),
        "node_agent": os.path.join(PROJECT_ROOT, "edge_agents", "agent", "node_agent.py"),
        "docker_compose": os.path.join(PROJECT_ROOT, "docker-compose.yml"),
        "models_registry": os.path.join(PROJECT_ROOT, "config", "models_registry.json"),
        "decision_weights": os.path.join(PROJECT_ROOT, "config", "decision_weights.json"),
        "test_manifest": TEST_MANIFEST_PATH,
    }
    if algorithms in (COLLECTION, DDQN_PAIR):
        tracked_files.update({
            "preganplus_scheduler": os.path.join(PROJECT_ROOT, "orchestrator", "scheduler", "preganplus_frozen.py"),
            "ddqn_scheduler": os.path.join(PROJECT_ROOT, "orchestrator", "scheduler", "ddqn.py"),
            "trainer": os.path.join(CURRENT_DIR, "train_ddqn.py"),
            "compose_ddqn": os.path.join(PROJECT_ROOT, "compose.ddqn.yml"),
            "compose_performance": os.path.join(PROJECT_ROOT, "compose.performance.yml"),
        })
    checkpoints = {
        name: _file_sha256(os.path.join(checkpoint_dir, name))
        for name in (
            "mobilenet_v3_small_oxford_iiit_pet_37.pth",
            "resnet18_oxford_iiit_pet_37.pth",
        )
    }

    docker_ver = subprocess.run(
        [docker_exe, "version", "--format", "{{.Server.Version}}"],
        capture_output=True, text=True, timeout=15,
    )
    container_info = subprocess.run(
        [docker_exe, "inspect", "--format", "{{.Name}}|{{.Config.Image}}|{{.Image}}", *ALL_AGENT_CONTAINERS, "edge-ai-orchestrator"],
        capture_output=True, text=True, timeout=15,
    )

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "orchestrator_url": base_url,
        "experiment_design": {
            "scenarios": {
                "S1": "Normal operation (no fault injected)",
                "S2": "CPU overload (real Python CPU burn inside edge-node-1-low, verified cgroup CPU >= 82%)",
                "S3": "RAM pressure (real touched allocation inside edge-node-1-low targeting 88.5% cgroup RAM, verified >= 85%)",
                "S4": "Network degradation (Linux tc netem egress delay 350ms +/- 50ms normal + 3% loss on edge-node-1-low eth0)",
                "S5": (
                    "Sudden node failure after batch 1 (the same edge node in each pair, rotated by seed)"
                    if algorithms in SPECIAL_MODES.values() else
                    "Sudden node failure (mid-run docker stop -t 1 on active edge node carrying batch-1 tasks)"
                ),
            },
            "algorithms": list(algorithms),
            "seeds": list(seeds),
            "tasks_per_run": tasks_per_run,
            "total_expected_runs": len(SCENARIOS) * len(seeds) * len(algorithms),
            "total_completed_runs": len(run_rows),
            "matched_block_count": len(SCENARIOS) * len(seeds),
            "randomization": "Algorithm execution order randomized per matched (scenario, seed) block using deterministic seed.",
            "workload_control": "Algorithms in each (scenario, seed) block receive identical images, ground-truth labels, models, accuracy floors, and deadlines.",
            "warm_model_policy": "Agent daemons pre-warm mobilenet_v3_small and resnet18 once at container startup; steady-state inference excludes container cold start.",
            "sla_definition": "SLA_MET requires completion_status == COMPLETED and end_to_end_latency_ms <= deadline_ms.",
            "recovery_aggregation_rule": "run-level recovery_time_ms is the arithmetic mean of recovery_time_ms across successful recovery events (success==True) in that run; NULL when 0 successful recoveries occurred. recovery_success_rate_pct is 100 * recovery_success_count / recovery_attempt_count, NULL when 0 attempts occurred.",
            "missing_measurement_policy": "Unmeasured or non-applicable metrics (e.g., recovery metrics without recovery events, replication_overhead_ms without REPLICATE, energy_joules) remain NULL (empty CSV cells), never zero-filled.",
        },
        "hardware_software": {
            "platform": platform.platform(),
            "python": sys.version,
            "cpu_model": platform.processor(),
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "docker_server_version": docker_ver.stdout.strip() if docker_ver.returncode == 0 else None,
            "containers": container_info.stdout.strip().splitlines() if container_info.returncode == 0 else [],
            "packages": sorted(
                f"{d.metadata['Name']}=={d.version}"
                for d in importlib.metadata.distributions()
                if d.metadata.get("Name") in {"torch", "torchvision", "fastapi", "uvicorn", "psutil", "requests", "scikit-learn", "pandas", "numpy"}
            ),
        },
        "config_hashes_sha256": {k: _file_sha256(p) for k, p in tracked_files.items()},
        "checkpoint_hashes_sha256": checkpoints,
    }


def validate_dataset(output_dir, expected_seeds, expected_tasks_per_run, algorithms=ALGORITHMS):
    """Run strict end-to-end validation on exported CSVs and write integrity_validation.json."""
    def _read(name):
        with open(os.path.join(output_dir, name), newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    runs = _read("run_metrics_long.csv")
    tasks = _read("task_events.csv")
    recoveries = _read("recovery_events.csv")

    expected_run_count = len(SCENARIOS) * len(expected_seeds) * len(algorithms)
    expected_blocks = {
        f"{scenario}-seed-{seed:02d}"
        for scenario in SCENARIOS
        for seed in expected_seeds
    }

    assert len(runs) == expected_run_count, f"Expected {expected_run_count} runs, got {len(runs)}"
    assert len({r["run_id"] for r in runs}) == len(runs), "Duplicate run_id detected"
    assert {r["scenario"] for r in runs} == set(SCENARIOS), "Missing scenarios"
    assert {r["paired_block_id"] for r in runs} == expected_blocks, "Block mismatch"

    for block in expected_blocks:
        members = [r for r in runs if r["paired_block_id"] == block]
        assert len(members) == len(algorithms), f"Block {block} has {len(members)} members"
        assert {r["algorithm"] for r in members} == set(algorithms), f"Block {block} missing algorithms"
        assert {int(r["run_order"]) for r in members} == set(range(1, len(algorithms) + 1)), f"Block {block} invalid run_order"
        assert len({(r["seed"], r["scenario"]) for r in members}) == 1, f"Block {block} mixes seed/scenario"
        if algorithms in SPECIAL_MODES.values() and members[0]["scenario"] == "S5":
            target = EDGE_NODES[int(members[0]["seed"]) % len(EDGE_NODES)]
            assert all(r["s5_target_node"] == target for r in members), f"Block {block} used a different S5 target"

    if algorithms == DDQN_PAIR:
        workloads = {r["run_id"]: set() for r in runs}
        for t in tasks:
            workloads[t["run_id"]].add((t["task_id"].rsplit("-task-", 1)[1], t["sample_id"],
                                         t["deadline_ms"], t["min_accuracy_pct"], t["requested_model"]))
        for block in expected_blocks:
            left, right = [workloads[r["run_id"]] for r in runs if r["paired_block_id"] == block]
            if left != right or len(left) != expected_tasks_per_run:
                raise ValueError(f"Unmatched workload in {block}")

    by_run = {r["run_id"]: r for r in runs}
    attempt_ids = [r["execution_attempt_id"] for r in tasks]
    assert all(attempt_ids), "Empty execution_attempt_id"
    assert len(set(attempt_ids)) == len(tasks), "Duplicate execution_attempt_id"

    logical_task_ids = {r["task_id"] for r in tasks}
    assert len(logical_task_ids) == expected_run_count * expected_tasks_per_run, (
        f"Expected {expected_run_count * expected_tasks_per_run} logical tasks, got {len(logical_task_ids)}"
    )

    for r in tasks:
        assert r["run_id"] in by_run
        assert r["attempt_status"] in {"COMPLETED", "INTERRUPTED", "NOT_STARTED", "FAILED", "NOT_DISPATCHED"}
        assert r["completion_status"] in {"COMPLETED", "FAILED"}
        if r["dispatched_at"] != "":
            assert float(r["created_at"]) <= float(r["dispatched_at"]) + 1e-6, ("created>dispatched", r["task_id"])
        if r["started_at"] != "" and r["dispatched_at"] != "":
            assert float(r["dispatched_at"]) <= float(r["started_at"]) + 1e-6, ("dispatched>started", r["task_id"])
        if r["attempt_status"] == "COMPLETED":
            assert r["started_at"] != "" and r["completed_at"] != ""
            assert float(r["started_at"]) <= float(r["completed_at"]) + 1e-6, ("started>completed", r["task_id"])
            assert r["inference_source"] == "actual_neural_network"
            assert float(r["inference_ms"]) > 0.0

    rec_ids = [r["recovery_event_id"] for r in recoveries]
    assert len(set(rec_ids)) == len(recoveries), "Duplicate recovery_event_id"
    task_run_lookup = {r["task_id"]: r["run_id"] for r in tasks}
    for r in recoveries:
        assert r["run_id"] in by_run
        assert r["task_id"] in task_run_lookup
        assert task_run_lookup[r["task_id"]] == r["run_id"]
        if r["fault_time"] != "" and r["detection_time"] != "":
            assert float(r["fault_time"]) <= float(r["detection_time"]) + 1e-6, ("fault>det", r["recovery_event_id"])
        if r["detection_time"] != "" and r["decision_time"] != "":
            assert float(r["detection_time"]) <= float(r["decision_time"]) + 1e-6, ("det>dec", r["recovery_event_id"])
        if r["restoration_time"] != "" and r["decision_time"] != "":
            assert float(r["decision_time"]) <= float(r["restoration_time"]) + 1e-6, ("dec>rest", r["recovery_event_id"])
        if r["recovery_execution_start"] != "" and r["restoration_time"] != "":
            assert float(r["recovery_execution_start"]) <= float(r["restoration_time"]) + 1e-6, ("exec>rest", r["recovery_event_id"])
        if r["success"] == "True" and r["fault_time"] != "":
            expected_rt = (float(r["restoration_time"]) - float(r["fault_time"])) * 1000.0
            assert math.isclose(float(r["recovery_time_ms"]), expected_rt, rel_tol=1e-6, abs_tol=1e-4)
        if r["success"] == "False":
            assert r["restoration_time"] == "" and r["recovery_time_ms"] == ""

    def _assert_close_or_null(row, col, val):
        raw = row[col]
        if val is None:
            assert raw == "", (row["run_id"], col, raw)
        else:
            assert math.isclose(float(raw), val, rel_tol=1e-6, abs_tol=1e-6), (row["run_id"], col, raw, val)

    for run in runs:
        rid = run["run_id"]
        r_tasks = [t for t in tasks if t["run_id"] == rid]
        r_recs = [rc for rc in recoveries if rc["run_id"] == rid]
        per_task = {}
        for t in r_tasks:
            per_task.setdefault(t["task_id"], t)
        logical = list(per_task.values())
        completed = [t for t in logical if t["completion_status"] == "COMPLETED"]
        failed = [t for t in logical if t["completion_status"] == "FAILED"]
        e2e = [float(t["end_to_end_latency_ms"]) for t in completed if t["end_to_end_latency_ms"] != ""]
        sla_met = sum(
            1 for tid in per_task
            if any(t["task_id"] == tid and t["deadline_result"] == "SLA_MET" for t in r_tasks)
        )
        succ_recs = [rc for rc in r_recs if rc["success"] == "True"]
        rec_times = [float(rc["recovery_time_ms"]) for rc in succ_recs if rc["recovery_time_ms"] != ""]
        actual_inf = sum(
            1 for t in r_tasks
            if t["inference_source"] == "actual_neural_network" and t["inference_ms"] != ""
        )

        assert int(run["task_count"]) == expected_tasks_per_run
        assert int(run["completed_tasks"]) == len(completed)
        assert int(run["failed_tasks"]) == len(failed)
        assert int(run["actual_inference_count"]) == actual_inf
        if completed:
            assert actual_inf >= len(completed)
        _assert_close_or_null(run, "mean_latency_ms", statistics.fmean(e2e) if e2e else None)
        _assert_close_or_null(run, "median_latency_ms", statistics.median(e2e) if e2e else None)
        _assert_close_or_null(run, "p95_latency_ms", _percentile(e2e, 95.0))
        _assert_close_or_null(run, "completion_rate_pct", 100.0 * len(completed) / expected_tasks_per_run)
        _assert_close_or_null(
            run, "sla_violation_rate_pct", 100.0 * (expected_tasks_per_run - sla_met) / expected_tasks_per_run
        )
        _assert_close_or_null(
            run, "recovery_success_rate_pct",
            100.0 * len(succ_recs) / len(r_recs) if r_recs else None,
        )
        _assert_close_or_null(
            run, "recovery_time_ms",
            statistics.fmean(rec_times) if rec_times else None,
        )
        assert run["energy_joules"] == ""
        assert 0.0 <= float(run["completion_rate_pct"]) <= 100.0
        assert 0.0 <= float(run["sla_violation_rate_pct"]) <= 100.0
        if run["cpu_utilization_pct"] != "":
            assert 0.0 <= float(run["cpu_utilization_pct"]) <= 100.0
        if run["memory_usage_mb"] != "":
            assert float(run["memory_usage_mb"]) > 0.0

    # Verify S5 generated real recovery events
    s5_runs = [r for r in runs if r["scenario"] == "S5"]
    s5_with_rec = sum(1 for r in s5_runs if int(r["recovery_attempt_count"]) > 0)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "run_count": len(runs),
        "expected_run_count": expected_run_count,
        "matched_blocks": len(expected_blocks),
        "scenarios_covered": sorted({r["scenario"] for r in runs}),
        "algorithms_covered": sorted({r["algorithm"] for r in runs}),
        "total_logical_tasks": len(logical_task_ids),
        "total_task_attempt_rows": len(tasks),
        "total_actual_inferences": sum(int(r["actual_inference_count"]) for r in runs),
        "total_completed_tasks": sum(int(r["completed_tasks"]) for r in runs),
        "total_failed_tasks": sum(int(r["failed_tasks"]) for r in runs),
        "total_recovery_events": len(recoveries),
        "successful_recovery_events": sum(1 for rc in recoveries if rc["success"] == "True"),
        "s5_runs_with_recovery_events": s5_with_rec,
        "null_preservation_counts": {
            "recovery_time_ms_null_rows": sum(1 for r in runs if r["recovery_time_ms"] == ""),
            "recovery_success_rate_pct_null_rows": sum(1 for r in runs if r["recovery_success_rate_pct"] == ""),
            "replication_overhead_ms_null_rows": sum(1 for r in runs if r["replication_overhead_ms"] == ""),
            "energy_joules_null_rows": sum(1 for r in runs if r["energy_joules"] == ""),
        },
        "checks": [
            "run_count_exact",
            "unique_run_ids",
            "complete_matched_blocks",
            "unique_execution_attempt_ids",
            "unique_recovery_event_ids",
            "timestamp_monotonicity",
            "actual_neural_network_inference_verified",
            "failed_tasks_and_attempts_retained",
            "missing_values_preserved_as_null",
            "metric_reconciliation_exact",
        ],
    }
    with open(os.path.join(output_dir, "integrity_validation.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def _load_checkpoints(ckpt_path):
    completed = {}
    records = []
    if not os.path.isfile(ckpt_path):
        return completed, records
    with open(ckpt_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rr = item["run_row"]
            key = (rr["scenario"], int(rr["seed"]), rr["algorithm"])
            if key not in completed:
                completed[key] = item
                records.append(item)
    return completed, records


def policy_identities(records, algorithms, tasks_per_run):
    """Verify that every dispatch used the same identified policy within each arm."""
    digests = {}
    for item in records:
        algo = item["run_row"]["algorithm"]
        placements = item.get("placements", [])
        if (algo not in algorithms or len(placements) != tasks_per_run
                or {p["task_id"] for p in placements} != {a["task_id"] for a in item["task_rows"]}):
            raise ValueError("Missing or mismatched dispatch evidence")
        for placement in placements:
            digest = placement["policy_trace"]["policy_sha256"]
            if digests.setdefault(algo, digest) != digest:
                raise ValueError("Policy changed during benchmark")
    if set(digests) != set(algorithms):
        raise ValueError("Missing policy records")
    if algorithms == DDQN_PAIR:
        from orchestrator.scheduler.preganplus_frozen import FROZEN_SHA256
        if (digests[DDQN_PAIR[0]] != FROZEN_SHA256 or not digests[DDQN_PAIR[1]]
                or digests[DDQN_PAIR[1]] == FROZEN_SHA256):
            raise ValueError("Expected distinct identified PreGAN+ and DDQN checkpoints")
    elif digests[COLLECTION[0]] is not None:
        raise ValueError("Expected exploration data")
    return digests


def _export_from_records(records, output_dir, base_url, docker_exe, seeds, tasks_per_run, algorithms=ALGORITHMS):
    ordered = sorted(
        records,
        key=lambda x: (
            int(x["run_row"]["seed"]),
            SCENARIOS.index(x["run_row"]["scenario"]),
            int(x["run_row"]["run_order"]),
        ),
    )
    run_rows = [item["run_row"] for item in ordered]
    task_rows = [tr for item in ordered for tr in item["task_rows"]]
    recovery_rows = [rr for item in ordered for rr in item["recovery_rows"]]

    _write_csv(os.path.join(output_dir, "run_metrics_long.csv"), RUN_COLUMNS, run_rows)
    _write_csv(os.path.join(output_dir, "task_events.csv"), TASK_COLUMNS, task_rows)
    _write_csv(os.path.join(output_dir, "recovery_events.csv"), RECOVERY_COLUMNS, recovery_rows)

    metadata = _collect_metadata(base_url, docker_exe, seeds, tasks_per_run, run_rows, algorithms)
    if algorithms in (COLLECTION, DDQN_PAIR):
        split = "validation" if algorithms == COLLECTION else "test"
        identities = policy_identities(records, algorithms, tasks_per_run)
        metadata["dataset_split"] = split
        metadata["policy_sha256"] = identities.get(DDQN_PAIR[1])
        metadata["policy_hashes_sha256"] = identities
        if algorithms == DDQN_PAIR:
            baseline = [p["policy_trace"] for r in records if r["run_row"]["algorithm"] == DDQN_PAIR[0]
                        for p in r["placements"]]
            metadata["preganplus_transfer"] = {
                "variant": "frozen Docker adaptation with simulator weights",
                "initial_placements": len(baseline),
                "cloud_fallbacks": sum("index" not in p for p in baseline),
                "alerts": sum(bool(p.get("alert_slots")) for p in baseline),
                "gan_accepted": sum(bool(p.get("gan_selected")) for p in baseline),
                "queued_moves": sum(p.get("queued_moves", 0) for p in baseline),
                "gan_changed_destination": sum(p.get("index") != p.get("gobi_index") for p in baseline),
            }
        metadata["manifest_sha256"] = _file_sha256(os.path.join(
            os.path.dirname(TEST_MANIFEST_PATH), split + "_manifest.csv"))
    with open(os.path.join(output_dir, "experiment_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    validation = validate_dataset(output_dir, seeds, tasks_per_run, algorithms)
    return validation


RUN_MODES = {
    "validation40": (2, "validation_40"),
    "pilot200": (10, "pilot_200"),
    "full600": (30, "final_600"),
    "preganplus200": (20, "preganplus_200"),
    "ddqn_train": (10, "ddqn_train"),
    "ddqn200": (20, "ddqn_200"),
}


def run_experiment(
    mode="pilot200",
    seeds=None,
    tasks_per_run=12,
    output_dir=None,
    base_url=None,
    docker_exe=None,
    resume=True,
    export_only=False,
    include_docker_stats=False,
    record_telemetry=False,
):
    base_url = (base_url or os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000")).rstrip("/")
    docker_exe = docker_exe or _default_docker_exe()
    if seeds is None:
        seed_values = list(DDQN_SEEDS.get(mode, range(RUN_MODES[mode][0])))
    else:
        seed_values = list(seeds)

    algorithms = SPECIAL_MODES.get(mode, ALGORITHMS)
    if mode in DDQN_SEEDS:
        if not output_dir or seed_values != list(DDQN_SEEDS[mode]) or tasks_per_run != 12:
            raise ValueError("DDQN requires --output-dir, standard seeds and 12 tasks per run")
        if not export_only and os.path.exists(output_dir) and os.listdir(output_dir):
            raise ValueError("DDQN requires a fresh directory to avoid mixing policies")
    if output_dir is None:
        folder = RUN_MODES[mode][1]
        output_dir = os.path.join(PROJECT_ROOT, "experiments", "results", folder)
    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "completed_runs.jsonl")
    snap_path = os.path.join(ckpt_dir, "run_snapshots.jsonl")

    if not resume and not export_only:
        for stale_path in (ckpt_path, snap_path):
            if os.path.exists(stale_path):
                os.remove(stale_path)

    completed_map, records = _load_checkpoints(ckpt_path) if (resume or export_only) else ({}, [])
    if mode in SPECIAL_MODES and any(key[2] not in algorithms for key in completed_map):
        raise ValueError("The output directory contains checkpoints from a different experiment")

    if not export_only:
        session = requests.Session()
        health = session.get(f"{base_url}/health", timeout=5)
        health.raise_for_status()
        if mode in DDQN_SEEDS:
            if not set(algorithms).issubset(health.json().get("scheduling_algorithms", [])):
                raise RuntimeError("DDQN mode unavailable. Start the correct policy first.")
            if algorithms == DDQN_PAIR:
                from orchestrator.scheduler.preganplus_frozen import FROZEN_SHA256
                if health.json().get("preganplus_sha256") != FROZEN_SHA256 or not health.json().get("policy_sha256"):
                    raise RuntimeError("Both the pinned PreGAN+ adaptation and the trained DDQN must be loaded")
            samples = ddqn_manifest("validation" if mode == "ddqn_train" else "test")
        else:
            samples = _load_test_manifest()
        image_cache = ImageCache()

        total_runs = len(seed_values) * len(SCENARIOS) * len(algorithms)
        done_count = len(completed_map)
        needs_os_cleanup = True
        needs_container_check = True

        for seed in seed_values:
            for scenario_id in SCENARIOS:
                scenario_idx = SCENARIOS.index(scenario_id) + 1
                algorithm_order = list(algorithms)
                random.Random(seed * 100 + scenario_idx).shuffle(algorithm_order)
                workload = _build_block_workload(
                    samples, image_cache, scenario_id, seed, tasks_per_run
                )
                for run_order, algorithm in enumerate(algorithm_order, start=1):
                    key = (scenario_id, int(seed), algorithm)
                    if key in completed_map:
                        continue
                    t0 = time.perf_counter()
                    try:
                        result = _execute_single_run(
                            session=session,
                            base_url=base_url,
                            docker_exe=docker_exe,
                            scenario_id=scenario_id,
                            seed=seed,
                            algorithm=algorithm,
                            run_order=run_order,
                            workload=workload,
                            cleanup_os=needs_os_cleanup,
                            check_containers=needs_container_check,
                            include_docker_stats=include_docker_stats,
                            fixed_s5_target=EDGE_NODES[seed % len(EDGE_NODES)] if mode in SPECIAL_MODES else None,
                            record_telemetry=record_telemetry,
                        )
                    except Exception:
                        needs_os_cleanup = True
                        needs_container_check = True
                        raise
                    if mode in DDQN_SEEDS:
                        expected = health.json().get("preganplus_sha256" if algorithm == DDQN_PAIR[0]
                                                     else "policy_sha256")
                        if (algorithm in DDQN_PAIR and not expected) or any(
                            p["policy_trace"]["policy_sha256"] != expected for p in result["placements"]
                        ):
                            raise RuntimeError("Unexpected DDQN policy change")
                    needs_os_cleanup = False
                    needs_container_check = scenario_id == "S5"
                    elapsed = time.perf_counter() - t0
                    snap_record = result.pop("snapshots")
                    with open(snap_path, "a", encoding="utf-8") as sh:
                        sh.write(json.dumps(snap_record) + "\n")
                        sh.flush()
                        os.fsync(sh.fileno())
                    with open(ckpt_path, "a", encoding="utf-8") as ch:
                        ch.write(json.dumps(result) + "\n")
                        ch.flush()
                        os.fsync(ch.fileno())
                    completed_map[key] = result
                    records.append(result)
                    done_count += 1
                    rr = result["run_row"]
                    lat_str = f"{rr['mean_latency_ms']:.1f}ms" if rr["mean_latency_ms"] is not None else "NULL"
                    print(
                        f"[{done_count}/{total_runs}] {rr['paired_block_id']} {algorithm} "
                        f"comp={rr['completion_rate_pct']:.1f}% sla_viol={rr['sla_violation_rate_pct']:.1f}% "
                        f"lat={lat_str} rec={rr['recovery_attempt_count']} "
                        f"({elapsed:.1f}s)",
                        flush=True,
                    )

    validation = _export_from_records(
        records, output_dir, base_url, docker_exe, seed_values, tasks_per_run, algorithms
    )
    return validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=tuple(RUN_MODES), default="pilot200")
    parser.add_argument("--tasks", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--api", default=None)
    parser.add_argument("--docker", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--record-telemetry", action="store_true",
                        help="Save timestamped cgroup samples in the run snapshot ledger")
    parser.add_argument(
        "--docker-stats",
        action="store_true",
        help="Capture slower docker stats --no-stream snapshots twice per run",
    )
    args = parser.parse_args()

    if args.validate_only:
        if args.mode in DDQN_SEEDS and (args.output_dir is None or args.seeds is not None):
            parser.error("Use --output-dir and the standard seeds for validation")
        seeds = args.seeds or list(DDQN_SEEDS.get(args.mode, range(RUN_MODES[args.mode][0])))
        out_dir = args.output_dir or os.path.join(
            PROJECT_ROOT, "experiments", "results",
            RUN_MODES[args.mode][1],
        )
        algorithms = SPECIAL_MODES.get(args.mode, ALGORITHMS)
        res = validate_dataset(out_dir, seeds, args.tasks, algorithms)
        print(json.dumps(res, indent=2))
        return

    res = run_experiment(
        mode=args.mode,
        seeds=args.seeds,
        tasks_per_run=args.tasks,
        output_dir=args.output_dir,
        base_url=args.api,
        docker_exe=args.docker,
        resume=not args.no_resume,
        export_only=args.export_only,
        include_docker_stats=args.docker_stats,
        record_telemetry=args.record_telemetry,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
