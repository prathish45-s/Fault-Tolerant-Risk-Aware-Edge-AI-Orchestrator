"""
Continuous Recovery Coordinator.
Monitors running and queued tasks, detects heartbeat loss, execution timeouts,
device overloads, and triggers autonomous re-orchestration.
"""

import time
from typing import List, Dict, Optional, Tuple
from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    RecoveryAction,
    OrchestratorDecision,
    RiskCategory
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

    def check_and_recover(self, node_tiers: Dict[str, str]) -> List[OrchestratorDecision]:
        """
        Executes a recovery sweep:
        1. Detects heartbeat drops and flags nodes.
        2. Inspects running/queued tasks on offline or high-risk nodes.
        3. Checks for execution timeouts.
        4. Re-orchestrates affected tasks via MultiActionDecisionEngine.
        """
        recovery_decisions: List[OrchestratorDecision] = []
        
        # 1. Check heartbeat timeouts
        timed_out_nodes = self.node_monitor.check_heartbeat_timeouts()
        telemetries = self.node_monitor.get_all_telemetries()

        # 2. Inspect active tasks
        active_tasks = [
            t for t in self.task_manager.list_tasks()
            if t.status in (TaskStatus.SCHEDULED, TaskStatus.RUNNING, TaskStatus.MIGRATING, TaskStatus.PENDING)
        ]

        now = time.time()
        for task in active_tasks:
            # Check execution timeout
            if task.started_at and (now - task.started_at) > self.execution_timeout_seconds:
                can_retry, updated_task = self.task_manager.record_failure_and_retry(
                    task.task_id,
                    task.assigned_node_id or "unknown",
                    f"Execution timed out (> {self.execution_timeout_seconds}s)"
                )
                if can_retry and updated_task:
                    dec = self.decision_engine.decide(
                        task=updated_task,
                        telemetries=telemetries,
                        cloud_worker=self.node_monitor.cloud_worker,
                        node_tiers=node_tiers
                    )
                    self.task_manager.record_decision(dec)
                    self._apply_decision(updated_task, dec)
                    recovery_decisions.append(dec)
                continue

            # Check if assigned node is down or timed out
            curr_node = task.assigned_node_id
            if curr_node and (curr_node in timed_out_nodes or not telemetries.get(curr_node, None) or not telemetries[curr_node].is_available):
                can_retry, updated_task = self.task_manager.record_failure_and_retry(
                    task.task_id,
                    curr_node,
                    "Heartbeat lost / device offline"
                )
                if can_retry and updated_task:
                    dec = self.decision_engine.decide(
                        task=updated_task,
                        telemetries=telemetries,
                        cloud_worker=self.node_monitor.cloud_worker,
                        node_tiers=node_tiers
                    )
                    self.task_manager.record_decision(dec)
                    self._apply_decision(updated_task, dec)
                    recovery_decisions.append(dec)
                continue

            # Check if node has suddenly entered CRITICAL risk while task is running/queued
            if curr_node and curr_node in telemetries:
                risk_eval = self.risk_engine.evaluate_node(telemetries[curr_node])
                if risk_eval.category == RiskCategory.CRITICAL:
                    dec = self.decision_engine.decide(
                        task=task,
                        telemetries=telemetries,
                        cloud_worker=self.node_monitor.cloud_worker,
                        node_tiers=node_tiers
                    )
                    if dec.action in (RecoveryAction.MIGRATE, RecoveryAction.CLOUD_FALLBACK, RecoveryAction.REPLICATE):
                        self.task_manager.record_decision(dec)
                        self._apply_decision(task, dec)
                        recovery_decisions.append(dec)

        return recovery_decisions

    def _apply_decision(self, task: InferenceTask, decision: OrchestratorDecision):
        if decision.action == RecoveryAction.MIGRATE:
            task.assigned_node_id = decision.target_node_id
            task.model_id = decision.selected_model_id
            # Reassignment is task-level retry from the original payload. Return it
            # to the dispatch queue; MIGRATING is not polled by agents.
            task.status = TaskStatus.SCHEDULED
        elif decision.action == RecoveryAction.SWITCH_MODEL:
            task.model_id = decision.selected_model_id
        elif decision.action == RecoveryAction.REPLICATE:
            task.replicated = True
            if decision.target_node_id:
                task.target_replicas = [task.assigned_node_id or "", decision.target_node_id]
        elif decision.action == RecoveryAction.CLOUD_FALLBACK:
            task.is_cloud_fallback = True
            task.assigned_node_id = decision.target_node_id
            task.status = TaskStatus.SCHEDULED
