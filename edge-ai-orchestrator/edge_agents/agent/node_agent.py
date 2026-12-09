"""
Edge Node Agent Daemon.
Runs independently on each edge device (or inside independent Docker containers).
Collects telemetry, handles local inference queues, executes workloads,
and communicates with the central orchestrator via REST or direct bus.
"""

import threading
import time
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
        self.local_queue: List[InferenceTask] = []
        self.active_tasks: Dict[str, InferenceTask] = {}
        self.completed_history: List[Dict[str, Any]] = []
        self.fail_probability: float = 0.0

    def get_telemetry(self) -> EdgeNodeTelemetry:
        with self._lock:
            q_len = len(self.local_queue)
            active_cnt = len(self.active_tasks)
            return self.collector.collect(current_queue_len=q_len, active_tasks=active_cnt)

    def enqueue_task(self, task: InferenceTask) -> bool:
        with self._lock:
            if not self.collector.is_offline:
                self.local_queue.append(task)
                return True
            return False

    def process_next_task(self) -> Optional[Dict[str, Any]]:
        """
        Pulls next task from queue and executes inference.
        Returns execution result dictionary or raises exception if node failed.
        """
        with self._lock:
            if not self.local_queue or self.collector.is_offline:
                return None
            task = self.local_queue.pop(0)
            self.active_tasks[task.task_id] = task

        try:
            model = self.model_registry.get_model(task.model_id) or self.model_registry.get_model("mobilenet_v3_small")
            result = self.inference_engine.execute_inference(
                task=task,
                model_profile=model,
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
