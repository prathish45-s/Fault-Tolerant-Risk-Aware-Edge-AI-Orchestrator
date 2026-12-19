"""
Edge Node Agent Daemon.
Runs independently on each edge device (or inside independent Docker containers).
Collects telemetry, handles local inference queues, executes workloads,
and communicates with the central orchestrator via REST or direct bus.
"""

import threading
import time
import os
import logging
import requests
import base64
from typing import Dict, List, Optional, Any
from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    EdgeNodeTelemetry,
    ModelProfile
)
from orchestrator.model_manager.registry import ModelRegistry
from edge_agents.monitoring.collector import ResourceCollector
from edge_agents.inference.engine import EdgeInferenceEngine

class EdgeNodeAgent:
    def __init__(
        self,
        node_id: str,
        name: str,
        tier: str,
        ram_total_mb: float = 4096.0,
        battery_powered: bool = False,
        initial_battery_pct: float = 100.0,
        base_temp_c: float = 45.0,
        base_latency_ms: float = 25.0,
        model_registry: Optional[ModelRegistry] = None
    ):
        self.node_id = node_id
        self.name = name
        self.tier = tier
        self.model_registry = model_registry or ModelRegistry()
        
        self.collector = ResourceCollector(
            node_id=node_id,
            tier=tier,
            ram_total_mb=ram_total_mb,
            battery_powered=battery_powered,
            initial_battery_pct=initial_battery_pct,
            base_temp_c=base_temp_c,
            base_latency_ms=base_latency_ms
        )
        self.inference_engine = EdgeInferenceEngine(node_tier=tier, model_registry=self.model_registry)

        self._lock = threading.Lock()
        self._queue_cv = threading.Condition(self._lock)
        self.local_queue: List[InferenceTask] = []
        self.active_tasks: Dict[str, InferenceTask] = {}
        self.completed_history: List[Dict[str, Any]] = []
        self.fail_probability: float = 0.0

    def get_telemetry(self) -> EdgeNodeTelemetry:
        with self._lock:
            q_len = len(self.local_queue)
            active_cnt = len(self.active_tasks)
        # Network probes and GPU sampling can block. The inference worker must
        # be able to claim and complete work while telemetry is being collected.
        return self.collector.collect(current_queue_len=q_len, active_tasks=active_cnt)

    def _pop_next_task(self) -> InferenceTask:
        # Called while holding the queue lock by both worker entry points.
        index = min(range(len(self.local_queue)), key=lambda i: (
            self.local_queue[i].created_at + self.local_queue[i].deadline_ms / 1000.0
        ))
        return self.local_queue.pop(index)

    def enqueue_task(self, task: InferenceTask) -> bool:
        with self._queue_cv:
            if not self.collector.is_offline:
                self.local_queue.append(task)
                self._queue_cv.notify_all()
                return True
            return False

    def clear_queue(self):
        with self._queue_cv:
            self.local_queue.clear()
            self._queue_cv.notify_all()

    def process_next_task(self) -> Optional[Dict[str, Any]]:
        """
        Pulls next task from queue and executes inference.
        Returns execution result dictionary or raises exception if node failed.
        """
        with self._lock:
            if not self.local_queue or self.collector.is_offline:
                return None
            task = self._pop_next_task()
            self.active_tasks[task.task_id] = task

        try:
            image_b64 = task.input_data_meta.get("image_base64")
            image_bytes = base64.b64decode(image_b64, validate=True) if image_b64 else None
            model = self.model_registry.get_model(task.model_id) or self.model_registry.get_model("mobilenet_v3_small")
            result = self.inference_engine.execute_inference(
                task=task,
                model_profile=model,
                image_bytes=image_bytes,
                fail_probability=self.fail_probability
            )
            with self._lock:
                self.active_tasks.pop(task.task_id, None)
                self.completed_history.append(result)
            return result
        except Exception as e:
            with self._lock:
                self.active_tasks.pop(task.task_id, None)
            raise e

    def trigger_fault(self, fault_type: str, params: Optional[Dict[str, Any]] = None):
        params = params or {}
        if fault_type == "cpu_overload":
            self.collector.set_artificial_load(cpu_load=params.get("cpu_percent", 95.0), ram_load_mb=0.0)
        elif fault_type == "ram_overload":
            self.collector.set_artificial_load(cpu_load=0.0, ram_load_mb=params.get("ram_load_mb", 3500.0))
        elif fault_type == "network_failure":
            self.collector.set_network_delay(delay_ms=params.get("latency_ms", 500.0))
        elif fault_type == "stop_node":
            self.collector.set_offline(True)
        elif fault_type == "task_failure":
            self.fail_probability = params.get("probability", 1.0)
        elif fault_type == "clear":
            self.collector.set_artificial_load(0.0, 0.0)
            self.collector.set_network_delay(0.0)
            self.collector.set_offline(False)
            self.fail_probability = 0.0


def _configure_runtime_and_prewarm(agent: EdgeNodeAgent):
    torch_threads = os.getenv("TORCH_NUM_THREADS")
    if torch_threads:
        try:
            import torch
            torch.set_num_threads(max(1, int(torch_threads)))
        except Exception as exc:
            logging.warning("Could not set TORCH_NUM_THREADS=%s: %s", torch_threads, exc)

    if os.getenv("PREWARM_MODELS", "true").lower() == "true":
        try:
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGB", (224, 224), color=(128, 128, 128)).save(buf, format="JPEG")
            warmup_bytes = buf.getvalue()
            for model_id in ("mobilenet_v3_small", "resnet18"):
                profile = agent.model_registry.get_model(model_id)
                if profile:
                    dummy_task = InferenceTask(
                        task_id=f"warmup-{agent.node_id}-{model_id}",
                        deadline_ms=60000.0,
                        min_accuracy_pct=0.0,
                        model_id=model_id,
                    )
                    agent.inference_engine.execute_inference(
                        task=dummy_task,
                        model_profile=profile,
                        image_bytes=warmup_bytes,
                    )
            logging.info("Pre-warmed models on %s (%s)", agent.node_id, agent.tier)
        except Exception as exc:
            logging.warning("Model warmup skipped on %s: %s", agent.node_id, exc)


def main():
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    node_id = os.getenv("NODE_ID", "edge-node-1")
    tier = os.getenv("NODE_TIER", "low")
    ram_total_mb = float(os.getenv("RAM_TOTAL_MB", "2048"))
    orchestrator_url = os.getenv("ORCHESTRATOR_URL", "http://orchestrator:8000").rstrip("/")

    agent = EdgeNodeAgent(
        node_id=node_id,
        name=os.getenv("NODE_NAME", node_id),
        tier=tier,
        ram_total_mb=ram_total_mb,
        battery_powered=os.getenv("BATTERY_POWERED", "false").lower() == "true"
    )
    _configure_runtime_and_prewarm(agent)

    attempt_map_lock = threading.Lock()
    attempt_ids_by_task: Dict[str, str] = {}
    enqueued_attempts: set = set()
    worker_session = requests.Session()
    hb_session = requests.Session()

    def task_worker():
        while True:
            with agent._queue_cv:
                while not agent.local_queue or agent.collector.is_offline:
                    agent._queue_cv.wait(timeout=0.5)
                task = agent._pop_next_task()
                agent.active_tasks[task.task_id] = task

            with attempt_map_lock:
                attempt_id = attempt_ids_by_task.pop(task.task_id, None)

            try:
                if attempt_id:
                    worker_session.post(
                        f"{orchestrator_url}/tasks/start",
                        json={"execution_attempt_id": attempt_id},
                        timeout=5.0,
                    ).raise_for_status()

                image_b64 = task.input_data_meta.get("image_base64")
                image_bytes = base64.b64decode(image_b64, validate=True) if image_b64 else None
                model = agent.model_registry.get_model(task.model_id) or agent.model_registry.get_model("mobilenet_v3_small")
                result = agent.inference_engine.execute_inference(
                    task=task,
                    model_profile=model,
                    image_bytes=image_bytes,
                    fail_probability=agent.fail_probability,
                )
                with agent._lock:
                    agent.active_tasks.pop(task.task_id, None)
                    agent.completed_history.append(result)

                result["node_id"] = node_id
                if attempt_id:
                    result["execution_attempt_id"] = attempt_id
                result["measured_accuracy_pct"] = (
                    (100.0 if result.get("accuracy_outcome") else 0.0)
                    if result.get("accuracy_outcome") is not None else None
                )
                worker_session.post(
                    f"{orchestrator_url}/tasks/result",
                    json=result,
                    timeout=10.0,
                ).raise_for_status()
            except Exception as exc:
                with agent._lock:
                    agent.active_tasks.pop(task.task_id, None)
                logging.exception("Task %s failed", task.task_id)
                try:
                    worker_session.post(
                        f"{orchestrator_url}/tasks/failure",
                        json={
                            "task_id": task.task_id,
                            "node_id": node_id,
                            "execution_attempt_id": attempt_id,
                            "reason": str(exc),
                        },
                        timeout=5.0,
                    ).raise_for_status()
                except requests.RequestException as report_exc:
                    logging.warning("Failed to report task failure for %s: %s", task.task_id, report_exc)

    worker_thread = threading.Thread(target=task_worker, name=f"worker-{node_id}", daemon=True)
    worker_thread.start()

    def wait_for_orchestrator():
        for _ in range(60):
            try:
                response = hb_session.get(f"{orchestrator_url}/health", timeout=2.0)
                if response.ok:
                    return True
            except requests.RequestException:
                pass
            time.sleep(1.0)
        return False

    if not wait_for_orchestrator():
        logging.error("Orchestrator did not become ready; agent will continue retrying")

    registered = False
    last_reset_token = None

    while True:
        telemetry = agent.get_telemetry()
        try:
            if not registered:
                reg = hb_session.post(
                    f"{orchestrator_url}/agents/register",
                    json={"telemetry": telemetry.to_dict(), "node_tier": tier},
                    timeout=5.0,
                )
                reg.raise_for_status()
                registered = True

            heartbeat = hb_session.post(
                f"{orchestrator_url}/agents/heartbeat",
                json=telemetry.to_dict(),
                timeout=5.0,
            )
            heartbeat.raise_for_status()
            hb_data = heartbeat.json()
            new_reset_token = hb_data.get("reset_token")
            if new_reset_token is not None and new_reset_token != last_reset_token:
                if last_reset_token is not None:
                    agent.clear_queue()
                    agent.trigger_fault("clear")
                    with attempt_map_lock:
                        attempt_ids_by_task.clear()
                        enqueued_attempts.clear()
                last_reset_token = new_reset_token

            for task_payload in hb_data.get("tasks", []):
                attempt_id = task_payload["execution_attempt_id"]
                with attempt_map_lock:
                    if attempt_id in enqueued_attempts:
                        continue
                    enqueued_attempts.add(attempt_id)
                    attempt_ids_by_task[task_payload["task_id"]] = attempt_id
                task = InferenceTask(
                    task_id=task_payload["task_id"],
                    created_at=task_payload.get("created_at", time.time()),
                    deadline_ms=task_payload.get("deadline_ms", 300.0),
                    min_accuracy_pct=task_payload.get("min_accuracy_pct", 65.0),
                    model_id=task_payload.get("model_id", "mobilenet_v3_small"),
                    assigned_node_id=node_id,
                    input_data_meta=task_payload.get("input_data_meta", {}),
                )
                agent.enqueue_task(task)
        except requests.RequestException as exc:
            registered = False
            logging.warning("Orchestrator communication failed: %s", exc)
        time.sleep(float(os.getenv("HEARTBEAT_INTERVAL_SECONDS", "2.0")))


if __name__ == "__main__":
    main()
