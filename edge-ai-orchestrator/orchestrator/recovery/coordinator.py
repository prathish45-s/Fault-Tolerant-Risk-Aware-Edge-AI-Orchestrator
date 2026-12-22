"""
Continuous Recovery Coordinator.
Monitors running and queued tasks, detects heartbeat loss, execution timeouts,
device overloads, and triggers autonomous re-orchestration.
"""

import time
from dataclasses import replace
from typing import List, Dict, Optional, Tuple, Any
from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    RecoveryAction,
    OrchestratorDecision,
    RiskCategory,
    SchedulingAlgorithm,
)
from orchestrator.task_manager.queue import TaskManager
from orchestrator.monitoring.heartbeat import NodeMonitor
from orchestrator.decision_engine.multi_action import MultiActionDecisionEngine
from orchestrator.risk_engine.risk_scorer import RiskEngine

class RecoveryCoordinator:
    def __init__(
        self,
        task_manager: TaskManager,
        node_monitor: NodeMonitor,
        decision_engine: MultiActionDecisionEngine,
        risk_engine: RiskEngine,
        execution_timeout_seconds: float = 12.0
    ):
        self.task_manager = task_manager
        self.node_monitor = node_monitor
        self.decision_engine = decision_engine
        self.risk_engine = risk_engine
        self.execution_timeout_seconds = execution_timeout_seconds

    def check_and_recover(
        self,
        node_tiers: Dict[str, str],
        schedulers: Optional[Dict[SchedulingAlgorithm, Any]] = None,
    ) -> List[OrchestratorDecision]:
        """
        Executes a recovery sweep:
        1. Detects heartbeat drops and flags nodes.
        2. Inspects running/queued tasks on offline or high-risk nodes.
        3. Checks for execution timeouts.
        4. Re-orchestrates affected tasks using each task's configured algorithm.
        """
        recovery_decisions: List[OrchestratorDecision] = []
        now = time.time()

        # 1. Check heartbeat timeouts
        timed_out_nodes = self.node_monitor.check_heartbeat_timeouts()
        telemetries = self.node_monitor.get_all_telemetries()

        # 2. Inspect active tasks
        active_tasks = [
            t for t in self.task_manager.list_tasks()
            if t.status in (TaskStatus.SCHEDULED, TaskStatus.RUNNING, TaskStatus.MIGRATING, TaskStatus.PENDING)
        ]

        if not active_tasks:
            return recovery_decisions

        # Reserve slots as retries are assigned, before the next heartbeat.
        pending = self.task_manager.count_pending_by_node()
        recovery_nodes = {
            nid: replace(node, queue_length=max(node.queue_length, pending.get(nid, 0)))
            for nid, node in telemetries.items()
        }

        def _decide_for_task(task_obj: InferenceTask, curr_node_id: Optional[str], timed_out=False) -> OrchestratorDecision:
            if task_obj.algorithm.uses_risk_recovery or not schedulers:
                candidates = recovery_nodes
                if timed_out and curr_node_id in candidates:
                    candidates = dict(recovery_nodes)
                    candidates[curr_node_id] = replace(candidates[curr_node_id], is_available=False)
                decision = self.decision_engine.decide(
                    task=task_obj,
                    telemetries=candidates,
                    cloud_worker=self.node_monitor.cloud_worker,
                    node_tiers=node_tiers,
                )
                target = recovery_nodes.get(decision.target_node_id)
                if target and decision.target_node_id != curr_node_id:
                    target.queue_length += 1
                return decision
            scheduler = schedulers.get(task_obj.algorithm)
            if scheduler is None:
                return self.decision_engine.decide(
                    task=task_obj,
                    telemetries=telemetries,
                    cloud_worker=self.node_monitor.cloud_worker,
                    node_tiers=node_tiers,
                )
            candidates = dict(recovery_nodes)
            if timed_out and curr_node_id in candidates:
                candidates[curr_node_id] = replace(candidates[curr_node_id], is_available=False)
            decision = scheduler.schedule(
                task_obj, candidates, node_tiers, self.decision_engine.model_registry
            )
            decision.source_node_id = curr_node_id
            if decision.action == RecoveryAction.KEEP and decision.target_node_id != curr_node_id:
                decision.action = RecoveryAction.MIGRATE
            return decision

        for task in active_tasks:
            # Check execution timeout
            if task.started_at and (now - task.started_at) > self.execution_timeout_seconds:
                curr_node = task.assigned_node_id
                can_retry, updated_task = self.task_manager.record_failure_and_retry(
                    task.task_id,
                    curr_node or "unknown",
                    f"Execution timed out (> {self.execution_timeout_seconds}s)"
                )
                if can_retry and updated_task:
                    dec = _decide_for_task(updated_task, curr_node, timed_out=True)
                    self.task_manager.record_decision(dec)
                    self._apply_decision(updated_task, dec)
                    recovery_decisions.append(dec)
                continue

            # Check if assigned node is down or timed out
            curr_node = task.assigned_node_id
            if task.replicated and task.target_replicas:
                any_replica_alive = any(
                    telemetries.get(rep) and telemetries[rep].is_available
                    for rep in task.target_replicas
                )
                if any_replica_alive:
                    continue
            if curr_node and (curr_node in timed_out_nodes or not telemetries.get(curr_node, None) or not telemetries[curr_node].is_available):
                can_retry, updated_task = self.task_manager.record_failure_and_retry(
                    task.task_id,
                    curr_node,
                    "Heartbeat lost / device offline"
                )
                if can_retry and updated_task:
                    dec = _decide_for_task(updated_task, curr_node)
                    self.task_manager.record_decision(dec)
                    self._apply_decision(updated_task, dec)
                    recovery_decisions.append(dec)
                continue

            # Proactive risk escalation is shared by rule-based and learned placements
            if (
                task.algorithm.uses_risk_recovery
                and curr_node
                and curr_node in telemetries
                and task.migration_count < self.task_manager.max_retries
            ):
                risk_eval = self.risk_engine.evaluate_node(telemetries[curr_node])
                if risk_eval.category == RiskCategory.CRITICAL:
                    dec = _decide_for_task(task, curr_node)
                    if dec.action in (RecoveryAction.MIGRATE, RecoveryAction.CLOUD_FALLBACK, RecoveryAction.REPLICATE):
                        if dec.action in (RecoveryAction.MIGRATE, RecoveryAction.CLOUD_FALLBACK):
                            task.migration_count += 1
                            task.started_at = None
                        self.task_manager.record_decision(dec)
                        self._apply_decision(task, dec)
                        recovery_decisions.append(dec)

        return recovery_decisions

    def _apply_decision(self, task: InferenceTask, decision: OrchestratorDecision):
        if decision.action == RecoveryAction.MIGRATE:
            task.assigned_node_id = decision.target_node_id
            task.model_id = decision.selected_model_id
            task.started_at = None
            task.scheduled_at = time.time()
            # Reassignment is task-level retry from the original payload. Return it
            # to the dispatch queue; MIGRATING is not polled by agents.
            task.status = TaskStatus.SCHEDULED
        elif decision.action == RecoveryAction.SWITCH_MODEL:
            task.model_id = decision.selected_model_id
            if task.status == TaskStatus.MIGRATING:
                task.started_at = None
                task.scheduled_at = time.time()
                task.status = TaskStatus.SCHEDULED
        elif decision.action == RecoveryAction.REPLICATE:
            task.replicated = True
            if decision.target_node_id:
                task.target_replicas = [task.assigned_node_id or "", decision.target_node_id]
            if task.status == TaskStatus.MIGRATING:
                task.started_at = None
                task.scheduled_at = time.time()
                task.status = TaskStatus.SCHEDULED
        elif decision.action == RecoveryAction.CLOUD_FALLBACK:
            task.is_cloud_fallback = True
            task.assigned_node_id = decision.target_node_id
            task.model_id = decision.selected_model_id
            task.started_at = None
            task.scheduled_at = time.time()
            task.status = TaskStatus.SCHEDULED
        elif decision.action == RecoveryAction.KEEP and task.status == TaskStatus.MIGRATING:
            # Post-failure re-scheduling on the same node must re-enter SCHEDULED so it can be re-dispatched.
            task.started_at = None
            task.scheduled_at = time.time()
            task.status = TaskStatus.SCHEDULED
