"""
FastAPI Orchestration Service.
Central REST API for edge nodes, client applications, and dashboard visualizers.
Includes SQLite persistence via OrchestratorDatabase.
"""

import time
import random
import os
import threading
import logging
import uuid
import csv
from typing import Dict, List, Any, Optional, Tuple
from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    EdgeNodeTelemetry,
    OrchestratorDecision,
    RecoveryAction,
    SchedulingAlgorithm
)
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.risk_engine.risk_scorer import RiskEngine
from orchestrator.decision_engine.multi_action import MultiActionDecisionEngine
from orchestrator.task_manager.queue import TaskManager
from orchestrator.task_manager.database import OrchestratorDatabase
from orchestrator.monitoring.heartbeat import NodeMonitor
from orchestrator.recovery.coordinator import RecoveryCoordinator
from orchestrator.scheduler.baselines import (
    RoundRobinScheduler,
    LeastLoadedScheduler,
    FixedThresholdScheduler,
    ProposedRiskAwareScheduler
)

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

class OrchestratorService:
    def __init__(self, db_path: Optional[str] = None):
        self.db = OrchestratorDatabase(db_path=db_path)
        self.model_registry = ModelRegistry()
        self.risk_engine = RiskEngine()
        self.decision_engine = MultiActionDecisionEngine(
            model_registry=self.model_registry,
            risk_engine=self.risk_engine
        )
        self.task_manager = TaskManager(max_retries=3)
        heartbeat_timeout = float(os.getenv("HEARTBEAT_TIMEOUT_SECONDS", "6.0"))
        self.node_monitor = NodeMonitor(heartbeat_timeout_seconds=heartbeat_timeout)
        self.recovery_coordinator = RecoveryCoordinator(
            task_manager=self.task_manager,
            node_monitor=self.node_monitor,
            decision_engine=self.decision_engine,
            risk_engine=self.risk_engine,
            execution_timeout_seconds=float(os.getenv("EXECUTION_TIMEOUT_SECONDS", "12.0")),
        )
        self.node_tiers: Dict[str, str] = {
            "edge-node-1": "low",
            "edge-node-2": "medium",
            "edge-node-3": "high"
        }
        self.schedulers = {
            SchedulingAlgorithm.ROUND_ROBIN: RoundRobinScheduler(),
            SchedulingAlgorithm.LEAST_LOADED: LeastLoadedScheduler(),
            SchedulingAlgorithm.FIXED_THRESHOLD: FixedThresholdScheduler(),
            SchedulingAlgorithm.PROPOSED_RISK_AWARE: ProposedRiskAwareScheduler(self.decision_engine)
        }
        self.preganplus_sha256 = None
        self.policy_sha256 = None
        policy = os.getenv("EDGE_DDQN_POLICY")
        if policy:
            from orchestrator.scheduler.ddqn import DoubleDQNScheduler
            if policy == "collect":
                self.schedulers[SchedulingAlgorithm.DDQN_COLLECT] = DoubleDQNScheduler(self.decision_engine)
            else:
                scheduler = DoubleDQNScheduler(self.decision_engine, policy)
                self.schedulers[SchedulingAlgorithm.RISK_AWARE_DDQN] = scheduler
                self.policy_sha256 = scheduler.digest
                if os.getenv("EDGE_PREGANPLUS") == "1":
                    from orchestrator.scheduler.preganplus_frozen import PreGANPlacement
                    baseline = PreGANPlacement(self.task_manager)
                    self.schedulers[SchedulingAlgorithm.PREGAN_PLUS_FROZEN] = baseline
                    self.preganplus_sha256 = baseline.model.digest
        self.execution_attempts: List[Dict[str, Any]] = []
        self.recovery_events: List[Dict[str, Any]] = []
        self.action_events: List[Dict[str, Any]] = []
        self.fault_events: Dict[str, Dict[str, Any]] = {}
        self._event_lock = threading.Lock()
        self._dispatched_nodes: Dict[str, set] = {}
        self._dispatched_epochs: Dict[str, Tuple[Tuple[int, int], set]] = {}
        self._last_telemetry_persist: Dict[str, float] = {}
        self.reset_token: str = uuid.uuid4().hex[:12]
        # Nodes become visible only after live agent registration.

    def reset_runtime_state(self, reset_db: bool = True):
        with self._event_lock:
            self.task_manager.reset()
            self.execution_attempts.clear()
            self.recovery_events.clear()
            self.action_events.clear()
            self.fault_events.clear()
            self._dispatched_nodes.clear()
            self._dispatched_epochs.clear()
            self._last_telemetry_persist.clear()
            self.node_monitor.reset_runtime_state()
            pregan = self.schedulers.get(SchedulingAlgorithm.PREGAN_PLUS_FROZEN)
            if pregan:
                pregan.reset()
            rr = self.schedulers.get(SchedulingAlgorithm.ROUND_ROBIN)
            if rr is not None and hasattr(rr, "reset"):
                rr.reset()
            self.reset_token = uuid.uuid4().hex[:12]
        if reset_db:
            self.db.clear_all()

    def _init_default_nodes(self):
        n1 = EdgeNodeTelemetry(
            node_id="edge-node-1",
            cpu_percent=32.0,
            ram_used_mb=780.0,
            ram_total_mb=2048.0,
            ram_percent=38.1,
            gpu_available=False,
            temperature_c=52.0,
            is_temperature_simulated=True,
            battery_percent=38.0,
            is_battery_simulated=True,
            network_latency_ms=45.0
        )
        n2 = EdgeNodeTelemetry(
            node_id="edge-node-2",
            cpu_percent=24.0,
            ram_used_mb=1450.0,
            ram_total_mb=4096.0,
            ram_percent=35.4,
            gpu_available=True,
            gpu_percent=18.0,
            temperature_c=44.0,
            is_temperature_simulated=True,
            battery_percent=100.0,
            is_battery_simulated=False,
            network_latency_ms=25.0
        )
        n3 = EdgeNodeTelemetry(
            node_id="edge-node-3",
            cpu_percent=16.0,
            ram_used_mb=3200.0,
            ram_total_mb=16384.0,
            ram_percent=19.5,
            gpu_available=True,
            gpu_percent=12.0,
            temperature_c=39.0,
            is_temperature_simulated=True,
            battery_percent=100.0,
            is_battery_simulated=False,
            network_latency_ms=12.0
        )
        for n in (n1, n2, n3):
            self.node_monitor.register_node(n)
            self.db.save_telemetry(n)

    def _apply_pregan_moves(self, decision):
        # Called under the same lock as agent dispatch. Recheck every queued task
        # since a worker may have claimed it during scheduler inference.
        applied = 0
        for tid, source, dest in decision.policy_trace.get("suggested_moves", []):
            queued = self.task_manager.get_task(tid)
            if (not queued or queued.algorithm != SchedulingAlgorithm.PREGAN_PLUS_FROZEN
                    or queued.status != TaskStatus.SCHEDULED or queued.assigned_node_id != source
                    or queued.migration_count):
                continue
            move = OrchestratorDecision(
                task_id=tid, action=RecoveryAction.MIGRATE, source_node_id=source, target_node_id=dest,
                selected_model_id=queued.model_id, rationale="PreGAN+ preemptive queued-task relocation")
            queued.assigned_node_id = dest
            queued.migration_count += 1
            queued.scheduled_at = move.timestamp
            self.task_manager.record_decision(move)
            self.db.save_decision(move)
            self.db.save_task(queued)
            self.action_events.append({
                "task_id": tid, "action": move.action.value, "source_node_id": source,
                "target_node_id": dest, "original_model_id": queued.model_id,
                "selected_model_id": queued.model_id, "reason": move.rationale,
                "decision_time": move.timestamp,
            })
            applied += 1
        decision.policy_trace["queued_moves"] = applied

    def submit_and_schedule(
        self,
        task: InferenceTask,
        algorithm: SchedulingAlgorithm = SchedulingAlgorithm.PROPOSED_RISK_AWARE
    ) -> Tuple[InferenceTask, OrchestratorDecision]:
        from dataclasses import replace as dc_replace

        if algorithm not in self.schedulers:
            raise ValueError(f"Unavailable algorithm: {algorithm}")
        task.algorithm = algorithm
        self.task_manager.submit_task(task)
        raw_telemetries = self.node_monitor.get_all_telemetries()
        pending_counts = self.task_manager.count_pending_by_node()
        telemetries = {
            nid: dc_replace(telem, queue_length=max(telem.queue_length, pending_counts.get(nid, 0)))
            for nid, telem in raw_telemetries.items()
        }

        if algorithm == SchedulingAlgorithm.PROPOSED_RISK_AWARE:
            decision = self.decision_engine.decide(
                task=task,
                telemetries=telemetries,
                cloud_worker=self.node_monitor.cloud_worker,
                node_tiers=self.node_tiers
            )
        else:
            scheduler = self.schedulers[algorithm]
            decision = scheduler.schedule(task, telemetries, self.node_tiers, self.model_registry)

        self.task_manager.record_decision(decision)
        self.db.save_decision(decision)
        with self._event_lock:
            if algorithm == SchedulingAlgorithm.PREGAN_PLUS_FROZEN:
                self._apply_pregan_moves(decision)
            self.action_events.append({
                "task_id": task.task_id,
                "action": decision.action.value,
                "source_node_id": decision.source_node_id,
                "target_node_id": decision.target_node_id,
                "original_model_id": task.model_id,
                "selected_model_id": decision.selected_model_id,
                "reason": decision.rationale,
                "decision_time": decision.timestamp,
            })
        
        task.assigned_node_id = decision.target_node_id
        task.model_id = decision.selected_model_id
        task.status = TaskStatus.SCHEDULED
        task.scheduled_at = time.time()
        task.replicated = decision.action == RecoveryAction.REPLICATE
        if task.replicated and decision.source_node_id and decision.target_node_id:
            task.assigned_node_id = decision.source_node_id
            task.target_replicas = [decision.source_node_id, decision.target_node_id]
        task.is_cloud_fallback = decision.action == RecoveryAction.CLOUD_FALLBACK
        self.db.save_task(task)
        
        return task, decision

    def update_node_resources(
        self,
        node_id: str,
        cpu_percent: Optional[float] = None,
        ram_percent: Optional[float] = None,
        temperature_c: Optional[float] = None,
        battery_percent: Optional[float] = None,
        network_latency_ms: Optional[float] = None
    ) -> Optional[EdgeNodeTelemetry]:
        telems = self.node_monitor.get_all_telemetries()
        telem = telems.get(node_id)
        if not telem:
            return None
        if cpu_percent is not None:
            telem.cpu_percent = float(cpu_percent)
        if ram_percent is not None:
            telem.ram_percent = float(ram_percent)
            telem.ram_used_mb = round((telem.ram_total_mb * telem.ram_percent) / 100.0, 1)
        if temperature_c is not None:
            telem.temperature_c = float(temperature_c)
        if battery_percent is not None:
            telem.battery_percent = float(battery_percent)
        if network_latency_ms is not None:
            telem.network_latency_ms = float(network_latency_ms)
        self.node_monitor.record_heartbeat(telem)
        self.db.save_telemetry(telem)
        return telem

    def trigger_task_failure(self, node_id: str = "edge-node-1") -> Dict[str, Any]:
        """
        Submits a task to node_id, injects an execution failure, and verifies autonomous
        retry & recovery reassignment.
        """
        task = InferenceTask(
            deadline_ms=220.0,
            min_accuracy_pct=65.0,
            model_id="mobilenet_v3_small",
            assigned_node_id=node_id,
            status=TaskStatus.RUNNING
        )
        self.task_manager.submit_task(task)
        self.task_manager.transition_status(task.task_id, TaskStatus.RUNNING, assigned_node_id=node_id)

        can_retry, updated_task = self.task_manager.record_failure_and_retry(
            task.task_id,
            node_id,
            "Simulated tensor kernel runtime fault"
        )
        telems = self.node_monitor.get_all_telemetries()
        # Temporarily penalize the failed node so decision engine migrates away
        if node_id in telems:
            telems[node_id].consecutive_failures += 2
            telems[node_id].cpu_percent = max(telems[node_id].cpu_percent, 86.0)

        dec = self.decision_engine.decide(
            task=updated_task,
            telemetries=telems,
            cloud_worker=self.node_monitor.cloud_worker,
            node_tiers=self.node_tiers
        )
        self.task_manager.record_decision(dec)
        self.db.save_decision(dec)
        self.db.save_task(updated_task)
        return {"task": updated_task.to_dict(), "recovery_decision": dec.to_dict()}

    def run_benchmark(self, num_tasks: int = 20, seed: int = 42) -> Dict[str, Any]:
        raise RuntimeError(
            "The legacy benchmark generated synthetic workload, latency, failures, "
            "recovery times, and energy. It has been disabled to prevent fabricated "
            "results. Use the real task API with registered agents and valid image "
            "inputs; a measured multi-run benchmark harness is still required."
        )

orchestrator_service = OrchestratorService()

if HAS_FASTAPI:
    app = FastAPI(title="Fault-Tolerant Risk-Aware Edge-AI Orchestrator API")
    _recovery_stop = threading.Event()
    _recovery_thread = None
    _benchmark_lock = threading.Lock()

    def _recovery_loop():
        while not _recovery_stop.wait(float(os.getenv("RECOVERY_SWEEP_INTERVAL_SECONDS", "2"))):
            try:
                sweep_started_at = time.time()
                decisions = orchestrator_service.recovery_coordinator.check_and_recover(
                    orchestrator_service.node_tiers,
                    schedulers=orchestrator_service.schedulers,
                )
                for decision in decisions:
                    orchestrator_service.db.save_decision(decision)
                    with orchestrator_service._event_lock:
                        orchestrator_service.action_events.append({
                            "task_id": decision.task_id,
                            "action": decision.action.value,
                            "source_node_id": decision.source_node_id,
                            "target_node_id": decision.target_node_id,
                            "original_model_id": (
                                orchestrator_service.task_manager.get_task(
                                    decision.task_id
                                ).model_id
                                if orchestrator_service.task_manager.get_task(
                                    decision.task_id
                                ) else None
                            ),
                            "selected_model_id": decision.selected_model_id,
                            "reason": decision.rationale,
                            "decision_time": decision.timestamp,
                        })
                    fault = orchestrator_service.fault_events.get(
                        decision.source_node_id or ""
                    )
                    raw_detection = orchestrator_service.node_monitor.timeout_detected_at.get(
                        decision.source_node_id or "", sweep_started_at
                    )
                    detection_time = min(raw_detection, decision.timestamp)
                    fault_time = fault.get("fault_time") if fault else None
                    if fault_time is not None and detection_time < fault_time:
                        detection_time = fault_time
                    event = {
                        "recovery_event_id": decision.decision_id or f"rec-{uuid.uuid4().hex[:12]}",
                        "task_id": decision.task_id,
                        "source_node_id": decision.source_node_id,
                        "target_node_id": decision.target_node_id,
                        "fault_time": fault_time,
                        "detection_time": detection_time,
                        "decision_time": decision.timestamp,
                        "recovery_execution_start": None,
                        "first_valid_result_time": None,
                        "recovery_action": decision.action.value,
                        "success": False,
                        "recovery_time_ms": None,
                        "decision_id": decision.decision_id,
                    }
                    with orchestrator_service._event_lock:
                        orchestrator_service.recovery_events.append(event)
                for task in orchestrator_service.task_manager.list_tasks():
                    if task.status in (TaskStatus.SCHEDULED, TaskStatus.MIGRATING, TaskStatus.FAILED):
                        orchestrator_service.db.save_task(task)
            except Exception:
                logging.exception("Background recovery sweep failed")

    @app.on_event("startup")
    def start_recovery_loop():
        global _recovery_thread
        _recovery_stop.clear()
        _recovery_thread = threading.Thread(target=_recovery_loop, name="recovery-sweeper", daemon=True)
        _recovery_thread.start()

    @app.on_event("shutdown")
    def stop_recovery_loop():
        _recovery_stop.set()
        if _recovery_thread and _recovery_thread.is_alive():
            _recovery_thread.join(timeout=3.0)

    def _camelize(value):
        if isinstance(value, list):
            return [_camelize(item) for item in value]
        if isinstance(value, dict):
            return {
                key.split("_")[0] + "".join(part.title() for part in key.split("_")[1:]): _camelize(item)
                for key, item in value.items()
            }
        return value

    @app.get("/health")
    def health_check():
        return {
            "status": "healthy",
            "db_records": orchestrator_service.db.count_persisted_records(),
            "policy_sha256": orchestrator_service.policy_sha256,
            "preganplus_sha256": orchestrator_service.preganplus_sha256,
            "scheduling_algorithms": [algorithm.value for algorithm in orchestrator_service.schedulers],
        }

    @app.get("/state")
    def get_state():
        telemetries = orchestrator_service.node_monitor.get_all_telemetries()
        nodes = []
        cloud_worker = None
        for telemetry in telemetries.values():
            risk = orchestrator_service.risk_engine.evaluate_node(telemetry)
            node = telemetry.to_dict()
            node.update({
                "risk_score": risk.risk_score,
                "risk_category": risk.category.value,
                "risk_confidence": risk.confidence,
                "contributing_factors": risk.contributing_factors,
            })
            if telemetry.node_id == "cloud-worker-1" or telemetry.tier == "cloud":
                cloud_worker = node
            else:
                nodes.append(node)
        tasks = []
        for task in orchestrator_service.task_manager.list_tasks():
            td = task.to_dict()
            meta = td.get("input_data_meta")
            if isinstance(meta, dict) and "image_base64" in meta:
                meta = dict(meta)
                meta.pop("image_base64", None)
                td["input_data_meta"] = meta
            tasks.append(td)
        decisions = []
        for decision in orchestrator_service.task_manager.get_decision_history():
            item = decision.to_dict()
            # Only the submitter needs the replay features. Avoid recurring state polling overhead.
            item.pop("policy_trace", None)
            decisions.append(item)
        return {
            "schedulingAlgorithms": [algo.value for algo in orchestrator_service.schedulers],
            "nodes": _camelize(nodes),
            "cloudWorker": _camelize(cloud_worker),
            "tasks": _camelize(tasks),
            "decisions": _camelize(decisions),
            "models": _camelize([model.to_dict() for model in orchestrator_service.model_registry.list_models()]),
            "summary": {
                "totalNodes": len(nodes),
                "healthyNodes": sum(1 for node in nodes if node["is_available"] and node["cpu_percent"] < 80),
                "overloadedNodes": sum(1 for node in nodes if node["is_available"] and node["cpu_percent"] >= 80),
                "failedNodes": sum(1 for node in nodes if not node["is_available"]),
                "activeTasks": sum(1 for task in tasks if task["status"] in {"SCHEDULED", "RUNNING", "MIGRATING", "PENDING"}),
                "completedTasks": sum(1 for task in tasks if task["status"] == "COMPLETED"),
                "failedTasks": sum(1 for task in tasks if task["status"] == "FAILED"),
            },
        }

    @app.post("/agents/register")
    def register_agent(payload: Dict[str, Any]):
        telemetry_payload = payload.get("telemetry", {})
        if not telemetry_payload.get("node_id"):
            raise HTTPException(status_code=400, detail="telemetry.node_id is required")
        telemetry_payload.setdefault("timestamp", time.time())
        telemetry_payload.setdefault("ram_total_mb", 4096.0)
        telemetry_payload.setdefault("tier", payload.get("node_tier", "unknown"))
        telemetry = EdgeNodeTelemetry(**{
            key: value for key, value in telemetry_payload.items()
            if key in EdgeNodeTelemetry.__dataclass_fields__
        })
        orchestrator_service.node_monitor.register_node(telemetry)
        if telemetry.tier == "cloud" or telemetry.node_id == "cloud-worker-1":
            orchestrator_service.node_monitor.cloud_worker = telemetry
        orchestrator_service.db.save_telemetry(telemetry)
        return {"registered": True, "node_id": telemetry.node_id}

    @app.post("/agents/heartbeat")
    def agent_heartbeat(payload: Dict[str, Any]):
        telemetry_payload = dict(payload)
        node_id = telemetry_payload.get("node_id")
        if not node_id:
            raise HTTPException(status_code=400, detail="node_id is required")
        telemetry = EdgeNodeTelemetry(**{
            key: value for key, value in telemetry_payload.items()
            if key in EdgeNodeTelemetry.__dataclass_fields__
        })
        orchestrator_service.node_monitor.record_heartbeat(telemetry)
        if telemetry.tier == "cloud" or telemetry.node_id == "cloud-worker-1":
            orchestrator_service.node_monitor.cloud_worker = telemetry
        now_mono = time.monotonic()
        last_saved = orchestrator_service._last_telemetry_persist.get(node_id, 0.0)
        if now_mono - last_saved >= 2.0:
            orchestrator_service._last_telemetry_persist[node_id] = now_mono
            orchestrator_service.db.save_telemetry(telemetry)

        dispatched = []
        with orchestrator_service._event_lock:
            for task in orchestrator_service.task_manager.list_tasks(None):
                if task.status not in (TaskStatus.SCHEDULED, TaskStatus.RUNNING):
                    continue
                if task.status == TaskStatus.RUNNING and not task.replicated:
                    continue
                eligible_nodes = set(task.target_replicas) if task.replicated else {task.assigned_node_id}
                if node_id not in eligible_nodes:
                    continue
                epoch = (task.retry_count, task.migration_count)
                prev_epoch, dispatched_nodes = orchestrator_service._dispatched_epochs.get(
                    task.task_id, (None, set())
                )
                if prev_epoch != epoch:
                    dispatched_nodes = set()
                    orchestrator_service._dispatched_epochs[task.task_id] = (epoch, dispatched_nodes)
                if node_id in dispatched_nodes:
                    continue
                attempt_id = f"attempt-{uuid.uuid4().hex}"
                dispatched_nodes.add(node_id)
                attempt = {
                    "execution_attempt_id": attempt_id,
                    "task_id": task.task_id,
                    "node_id": node_id,
                    "model_id": task.model_id,
                    "decision_action": (
                        orchestrator_service.task_manager.get_decision_history(
                            task.task_id, limit=1
                        )[-1].action.value
                        if orchestrator_service.task_manager.get_decision_history(
                            task.task_id, limit=1
                        ) else "KEEP"
                    ),
                    "dispatched_at": time.time(),
                    "started_at": None,
                    "completed_at": None,
                    "accepted": False,
                    "reason": None,
                    "execution_time_ms": None,
                    "model_loading_time_ms": None,
                    "device_type": None,
                }
                orchestrator_service.execution_attempts.append(attempt)
                dispatched.append({
                    "task_id": task.task_id,
                    "execution_attempt_id": attempt_id,
                    "created_at": task.created_at,
                    "deadline_ms": task.deadline_ms,
                    "min_accuracy_pct": task.min_accuracy_pct,
                    "model_id": task.model_id,
                    "input_data_meta": task.input_data_meta
                })
                if task.status == TaskStatus.SCHEDULED:
                    orchestrator_service.task_manager.transition_status(
                        task.task_id,
                        TaskStatus.RUNNING,
                        assigned_node_id=node_id
                    )
        return {"ok": True, "tasks": dispatched, "reset_token": orchestrator_service.reset_token}

    @app.post("/tasks/start")
    def task_attempt_started(payload: Dict[str, Any]):
        attempt_id = payload.get("execution_attempt_id")
        if not attempt_id:
            raise HTTPException(status_code=400, detail="execution_attempt_id is required")
        now = time.time()
        with orchestrator_service._event_lock:
            attempt = next(
                (
                    item for item in orchestrator_service.execution_attempts
                    if item["execution_attempt_id"] == attempt_id
                ),
                None,
            )
            if attempt is None:
                raise HTTPException(status_code=404, detail="execution attempt not found")
            attempt["started_at"] = now
        return {"started": True, "started_at": now}

    @app.post("/tasks/submit")
    def submit_task(payload: Dict[str, Any]):
        task = InferenceTask(
            task_id=str(payload.get("task_id") or payload.get("taskId") or f"task-{uuid.uuid4().hex[:8]}"),
            deadline_ms=float(payload.get("deadline_ms", payload.get("deadlineMs", 300.0))),
            min_accuracy_pct=float(payload.get("min_accuracy_pct", payload.get("minAccuracyPct", 65.0))),
            model_id=str(payload.get("model_id", payload.get("modelId", "mobilenet_v3_small"))),
            assigned_node_id=payload.get("assigned_node_id", payload.get("assignedNodeId")),
            input_data_meta={
                "image_path": payload.get("image_path"),
                "image_base64": payload.get("image_base64", payload.get("imageBase64")),
                "ground_truth_label": payload.get("ground_truth_label"),
                "sample_image_name": payload.get("sampleImageName")
            }
        )
        algorithm_name = str(payload.get("algorithm", "PROPOSED_RISK_AWARE"))
        try:
            algorithm = SchedulingAlgorithm(algorithm_name)
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Unknown scheduling algorithm: {algorithm_name}")
        if algorithm not in orchestrator_service.schedulers:
            raise HTTPException(status_code=503, detail=f"Scheduling algorithm is unavailable: {algorithm_name}")
        scheduled_task, decision = orchestrator_service.submit_and_schedule(task, algorithm)
        orchestrator_service.db.save_task(scheduled_task)
        return {"task": scheduled_task.to_dict(), "decision": decision.to_dict()}

    @app.post("/tasks/result")
    def submit_task_result(payload: Dict[str, Any]):
        task_id = payload.get("task_id")
        if not task_id:
            raise HTTPException(status_code=400, detail="task_id is required")
        attempt_id = payload.get("execution_attempt_id")
        with orchestrator_service._event_lock:
            attempt = next(
                (
                    item for item in orchestrator_service.execution_attempts
                    if attempt_id and item["execution_attempt_id"] == attempt_id
                ),
                None,
            )
            if attempt:
                attempt["completed_at"] = time.time()
                attempt["execution_time_ms"] = payload.get("execution_time_ms")
                attempt["model_loading_time_ms"] = payload.get("model_loading_time_ms")
                attempt["device_type"] = payload.get("device_type")
                attempt["checkpoint_sha256"] = payload.get("checkpoint_sha256")
                attempt["predicted_label"] = payload.get("predicted_label")
                attempt["ground_truth_label"] = payload.get("ground_truth_label")
                attempt["accuracy_outcome"] = payload.get("accuracy_outcome")
                attempt["inference_source"] = payload.get("inference_source")
                attempt["network_latency_ms"] = (
                    orchestrator_service.node_monitor.get_all_telemetries()
                    .get(attempt["node_id"]).network_latency_ms
                    if orchestrator_service.node_monitor.get_all_telemetries().get(
                        attempt["node_id"]
                    ) else None
                )
        accepted, task, reason = orchestrator_service.task_manager.claim_completion(
            task_id=task_id,
            node_id=payload.get("node_id", payload.get("tier", "unknown")),
            execution_time_ms=float(payload.get("execution_time_ms", 0.0)),
            accuracy_pct=float(payload["measured_accuracy_pct"]) if payload.get("measured_accuracy_pct") is not None else None,
            predicted_label=payload.get("predicted_label", ""),
            confidence=float(payload.get("confidence_score", 0.0)),
            energy_joules=float(payload["energy_consumed_joules"]) if payload.get("energy_consumed_joules") is not None else None
        )
        if attempt:
            with orchestrator_service._event_lock:
                attempt["accepted"] = accepted
                attempt["reason"] = reason
                attempt["predicted_label"] = payload.get("predicted_label")
                attempt["confidence_score"] = payload.get("confidence_score")
                attempt["result_received_at"] = time.time()
                if accepted:
                    pending_events = [
                        event for event in reversed(orchestrator_service.recovery_events)
                        if event["task_id"] == task_id
                        and event["first_valid_result_time"] is None
                    ]
                    event = next(
                        (
                            item for item in pending_events
                            if item.get("target_node_id") == attempt.get("node_id")
                            and item.get("fault_time") is not None
                        ),
                        next(
                            (
                                item for item in pending_events
                                if item.get("target_node_id") == attempt.get("node_id")
                            ),
                            next(
                                (item for item in pending_events if item.get("fault_time") is not None),
                                pending_events[0] if pending_events else None,
                            ),
                        ),
                    )
                    if event is not None:
                        event["first_valid_result_time"] = attempt["result_received_at"]
                        event["recovery_execution_start"] = attempt.get("started_at")
                        event["success"] = True
                        if event.get("fault_time") is not None:
                            event["recovery_time_ms"] = (
                                event["first_valid_result_time"] - event["fault_time"]
                            ) * 1000.0
        if task:
            orchestrator_service.db.save_task(task)
        return {"accepted": accepted, "task": task.to_dict() if task else None, "reason": reason}

    @app.post("/tasks/failure")
    def submit_task_failure(payload: Dict[str, Any]):
        task_id = payload.get("task_id")
        failed_node_id = payload.get("node_id", "unknown")
        attempt_id = payload.get("execution_attempt_id")
        failed_at = time.time()
        reason = payload.get("reason", "Inference execution failure")
        with orchestrator_service._event_lock:
            if attempt_id:
                attempt = next(
                    (
                        item for item in orchestrator_service.execution_attempts
                        if item["execution_attempt_id"] == attempt_id
                    ),
                    None,
                )
                if attempt:
                    attempt["completed_at"] = failed_at
                    attempt["result_received_at"] = failed_at
                    attempt["accepted"] = False
                    attempt["reason"] = reason
        can_retry, task = orchestrator_service.task_manager.record_failure_and_retry(
            task_id,
            failed_node_id,
            reason
        )
        if can_retry and task:
            telemetries = orchestrator_service.node_monitor.get_all_telemetries()
            if failed_node_id in telemetries:
                from dataclasses import replace
                telemetries = dict(telemetries)
                telemetries[failed_node_id] = replace(telemetries[failed_node_id], is_available=False)
            if task.algorithm.uses_risk_recovery:
                decision = orchestrator_service.decision_engine.decide(
                    task=task,
                    telemetries=telemetries,
                    cloud_worker=orchestrator_service.node_monitor.cloud_worker,
                    node_tiers=orchestrator_service.node_tiers
                )
            else:
                scheduler = orchestrator_service.schedulers[task.algorithm]
                decision = scheduler.schedule(
                    task, telemetries, orchestrator_service.node_tiers, orchestrator_service.model_registry
                )
                decision.source_node_id = failed_node_id
                if decision.action == RecoveryAction.KEEP and decision.target_node_id != failed_node_id:
                    decision.action = RecoveryAction.MIGRATE
            orchestrator_service.task_manager.record_decision(decision)
            task.status = TaskStatus.SCHEDULED
            task.assigned_node_id = decision.target_node_id
            task.model_id = decision.selected_model_id
            task.started_at = None
            task.scheduled_at = time.time()
            orchestrator_service.db.save_decision(decision)
            with orchestrator_service._event_lock:
                orchestrator_service.recovery_events.append({
                    "recovery_event_id": decision.decision_id or f"rec-{uuid.uuid4().hex[:12]}",
                    "task_id": task_id,
                    "source_node_id": failed_node_id,
                    "target_node_id": decision.target_node_id,
                    "fault_time": failed_at,
                    "detection_time": failed_at,
                    "decision_time": decision.timestamp,
                    "recovery_execution_start": None,
                    "first_valid_result_time": None,
                    "recovery_action": decision.action.value,
                    "success": False,
                    "recovery_time_ms": None,
                    "decision_id": decision.decision_id,
                })
        if task:
            orchestrator_service.db.save_task(task)
        return {"can_retry": can_retry, "task": task.to_dict() if task else None}

    @app.post("/fault")
    def inject_fault(payload: Dict[str, Any]):
        node_id = payload.get("node_id", payload.get("nodeId"))
        fault_type = payload.get("fault_type", payload.get("faultType"))
        if not node_id or not fault_type:
            raise HTTPException(status_code=400, detail="node_id and fault_type are required")
        orchestrator_service.node_monitor.inject_fault(
            node_id,
            fault_type,
            payload.get("params")
        )
        if fault_type == "clear":
            orchestrator_service.fault_events.pop(node_id, None)
        else:
            orchestrator_service.fault_events[node_id] = {
                "fault_type": fault_type,
                "fault_time": time.time(),
            }
        return {"success": True, "node_id": node_id, "fault_type": fault_type}

    @app.post("/fault-events/start")
    def record_external_fault_start(payload: Dict[str, Any]):
        node_id = payload.get("node_id")
        if not node_id:
            raise HTTPException(status_code=400, detail="node_id is required")
        fault_time = time.time()
        orchestrator_service.fault_events[node_id] = {
            "fault_type": payload.get("fault_type", "external_node_shutdown"),
            "fault_time": fault_time,
        }
        return {"node_id": node_id, "fault_time": fault_time}

    @app.post("/restart-node")
    def restart_node(payload: Dict[str, Any]):
        node_id = payload.get("node_id", payload.get("nodeId"))
        if not node_id:
            raise HTTPException(status_code=400, detail="node_id is required")
        orchestrator_service.node_monitor.restart_node(node_id)
        return {"success": True, "node_id": node_id}

    @app.post("/node-resources")
    def update_node_resources(payload: Dict[str, Any]):
        node_id = payload.get("node_id", payload.get("nodeId"))
        if not node_id:
            raise HTTPException(status_code=400, detail="node_id is required")
        telem = orchestrator_service.update_node_resources(
            node_id=node_id,
            cpu_percent=payload.get("cpu_percent", payload.get("cpuPercent")),
            ram_percent=payload.get("ram_percent", payload.get("ramPercent")),
            temperature_c=payload.get("temperature_c", payload.get("temperatureC")),
            battery_percent=payload.get("battery_percent", payload.get("batteryPercent")),
            network_latency_ms=payload.get("network_latency_ms", payload.get("networkLatencyMs"))
        )
        return {"success": telem is not None, "node": telem.to_dict() if telem else None}

    @app.post("/benchmark")
    def run_benchmark(payload: Dict[str, Any]):
        try:
            tasks_per_algorithm = int(
                payload.get("numTasks", payload.get("num_tasks", 1))
            )
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="numTasks must be an integer")
        if not 1 <= tasks_per_algorithm <= 50:
            raise HTTPException(
                status_code=400,
                detail="numTasks must be between 1 and 50 per scheduling algorithm",
            )
        if not _benchmark_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="A measured benchmark is already running",
            )

        benchmark_id = f"ui-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        output_dir = os.path.join(
            project_root, "experiments", "results", "research_validation",
            "benchmark-lab", benchmark_id,
        )
        try:
            from experiments.validated_smoke_matrix import run_matrix

            run_rows = run_matrix(
                "http://127.0.0.1:8000",
                output_dir,
                seed=int(time.time()),
                tasks_per_run=tasks_per_algorithm,
                scenarios={"S1": None},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Measured benchmark failed: {exc}",
            ) from exc
        finally:
            _benchmark_lock.release()

        metrics = {}
        for row in run_rows:
            total = int(row["tasks_submitted"])
            migrations_or_recoveries = sum(
                int(row[name]) for name in (
                    "migration_count", "replication_count", "cloud_fallback_count"
                )
            )
            metrics[row["algorithm"]] = {
                "algorithm": row["algorithm"],
                "totalTasks": total,
                "completed": int(row["tasks_completed"]),
                "failed": int(row["tasks_failed"]),
                "completionRatePct": float(row["completion_rate_pct"]),
                "failureRatePct": float(row["task_failure_rate_pct"]),
                "slaViolations": int(row["sla_violations"]),
                "slaViolationRatePct": (
                    100.0 * int(row["sla_violations"]) / total if total else 0.0
                ),
                "avgLatencyMs": row["mean_e2e_latency_ms"],
                "avgCpuPct": None,
                "avgRamPct": None,
                "throughputTasksPerSec": float(row["throughput_tasks_per_s"]),
                "avgRecoveryTimeMs": row["mean_recovery_time_ms"],
                "unnecessaryMigrations": None,
                "successfulRecoveries": int(row["recovery_success_count"]),
                "avgEnergyJoules": None,
                "migrationsOrRecoveries": migrations_or_recoveries,
            }
        return metrics

    @app.post("/trigger-task-failure")
    def trigger_task_failure(payload: Dict[str, Any]):
        return orchestrator_service.trigger_task_failure(
            payload.get("node_id", payload.get("nodeId", "edge-node-1"))
        )

    @app.post("/recovery/sweep")
    def recovery_sweep():
        decisions = orchestrator_service.recovery_coordinator.check_and_recover(
            orchestrator_service.node_tiers
        )
        for decision in decisions:
            orchestrator_service.db.save_decision(decision)
        return {"decisions": [decision.to_dict() for decision in decisions]}

    @app.post("/admin/reset")
    def reset_orchestrator(payload: Optional[Dict[str, Any]] = None):
        reset_db = True if payload is None else bool(payload.get("reset_db", True))
        orchestrator_service.reset_runtime_state(reset_db=reset_db)
        return {"reset": True, "reset_token": orchestrator_service.reset_token}

    @app.get("/events")
    def get_events():
        with orchestrator_service._event_lock:
            return {
                "execution_attempts": list(orchestrator_service.execution_attempts),
                "recovery_events": list(orchestrator_service.recovery_events),
                "action_events": list(orchestrator_service.action_events),
            }

    if __name__ == "__main__":
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("ORCHESTRATOR_PORT", "8000")))
