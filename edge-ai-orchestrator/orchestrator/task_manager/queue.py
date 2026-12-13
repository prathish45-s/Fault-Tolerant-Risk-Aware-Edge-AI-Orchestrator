"""
Task Queue, State Tracker, and Deduplication Manager.
Guarantees:
- Safe task-state tracking across migrations
- Exactly-once task completion semantics (idempotency locks for replicated tasks)
- Safe retry budgeting and failure tracking
- Complete audit history of scheduling and recovery decisions
"""

import threading
import time
from typing import Dict, List, Optional, Set, Tuple, Any
from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    OrchestratorDecision,
    RecoveryAction
)

class TaskManager:
    def __init__(self, max_retries: int = 3):
        self._lock = threading.Lock()
        self.max_retries = max_retries
        
        # In-memory storage with optional persistence hooks
        self.tasks: Dict[str, InferenceTask] = {}
        self.decisions_log: List[OrchestratorDecision] = []
        
        # Deduplication & idempotency sets
        # If a task is replicated, only the FIRST completion is recorded as successful
        self._completed_task_ids: Set[str] = set()
        self._in_flight_claims: Dict[str, str] = {}  # task_id -> winning_node_id

    def submit_task(self, task: InferenceTask) -> InferenceTask:
        with self._lock:
            task.status = TaskStatus.PENDING
            task.created_at = time.time()
            self.tasks[task.task_id] = task
            return task

    def get_task(self, task_id: str) -> Optional[InferenceTask]:
        with self._lock:
            return self.tasks.get(task_id)

    def list_tasks(self, status: Optional[TaskStatus] = None) -> List[InferenceTask]:
        with self._lock:
            if status is None:
                return list(self.tasks.values())
            return [t for t in self.tasks.values() if t.status == status]

    def record_decision(self, decision: OrchestratorDecision):
        with self._lock:
            self.decisions_log.append(decision)

    def get_decision_history(self, task_id: Optional[str] = None, limit: int = 100) -> List[OrchestratorDecision]:
        with self._lock:
            if task_id:
                filtered = [d for d in self.decisions_log if d.task_id == task_id]
                return filtered[-limit:]
            return self.decisions_log[-limit:]

    def transition_status(
        self,
        task_id: str,
        new_status: TaskStatus,
        assigned_node_id: Optional[str] = None,
        model_id: Optional[str] = None,
        error_message: Optional[str] = None
    ) -> Optional[InferenceTask]:
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                return None

            # Guard against updating already completed tasks (prevents duplicate completion)
            if task.status == TaskStatus.COMPLETED and new_status != TaskStatus.COMPLETED:
                return task

            task.status = new_status
            if assigned_node_id:
                task.assigned_node_id = assigned_node_id
            if model_id:
                task.model_id = model_id
            if error_message:
                task.error_message = error_message

            if new_status == TaskStatus.RUNNING and not task.started_at:
                task.started_at = time.time()

            return task

    def claim_completion(
        self,
        task_id: str,
        node_id: str,
        execution_time_ms: float,
        accuracy_pct: Optional[float],
        predicted_label: str,
        confidence: float,
        energy_joules: Optional[float]
    ) -> Tuple[bool, Optional[InferenceTask], str]:
        """
        Thread-safe duplicate prevention for replicated tasks.
        Returns: (is_accepted, task, reason)
        If task was already completed by another replica, returns False and reason 'DUPLICATE_SUPPRESSED'.
        """
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                return False, None, "TASK_NOT_FOUND"

            if task_id in self._completed_task_ids or task.status == TaskStatus.COMPLETED:
                winning_node = self._in_flight_claims.get(task_id, "unknown")
                return False, task, f"DUPLICATE_SUPPRESSED: Task already completed by {winning_node}"

            # Claim completion
            self._completed_task_ids.add(task_id)
            self._in_flight_claims[task_id] = node_id

            task.status = TaskStatus.COMPLETED
            task.completed_at = time.time()
            task.execution_time_ms = execution_time_ms
            task.measured_accuracy_pct = accuracy_pct
            task.predicted_label = predicted_label
            task.confidence_score = confidence
            task.energy_consumed_joules = energy_joules
            
            # Check SLA deadline violation (execution-only and end-to-end)
            if execution_time_ms > task.deadline_ms:
                task.sla_violated = True
            e2e_ms = (task.completed_at - task.created_at) * 1000.0
            task.e2e_sla_violated = e2e_ms > task.deadline_ms

            return True, task, "ACCEPTED"

    def record_failure_and_retry(
        self,
        task_id: str,
        failed_node_id: str,
        reason: str
    ) -> Tuple[bool, Optional[InferenceTask]]:
        """
        Handles execution failure. If retries remain, returns (True, task) for re-orchestration.
        Otherwise marks as FAILED.
        """
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                return False, None

            # If already completed by another replica, ignore the failure
            if task_id in self._completed_task_ids or task.status == TaskStatus.COMPLETED:
                return False, task

            task.retry_count += 1
            task.error_message = f"Failed on {failed_node_id}: {reason}"

            if task.retry_count <= self.max_retries:
                task.status = TaskStatus.MIGRATING
                task.migration_count += 1
                task.started_at = None
                return True, task
            else:
                task.status = TaskStatus.FAILED
                task.completed_at = time.time()
                return False, task

    def count_pending_by_node(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        with self._lock:
            for task in self.tasks.values():
                if task.assigned_node_id and task.status in (
                    TaskStatus.PENDING,
                    TaskStatus.QUEUED,
                    TaskStatus.SCHEDULED,
                    TaskStatus.RUNNING,
                    TaskStatus.MIGRATING,
                ):
                    counts[task.assigned_node_id] = counts.get(task.assigned_node_id, 0) + 1
        return counts

    def reset(self):
        with self._lock:
            self.tasks.clear()
            self.decisions_log.clear()
            self._completed_task_ids.clear()
            self._in_flight_claims.clear()
