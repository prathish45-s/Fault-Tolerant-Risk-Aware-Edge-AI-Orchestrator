"""
Scheduler Baselines for Experimental Evaluation.
Implements:
1. RoundRobinScheduler: Classic static circular distribution.
2. LeastLoadedScheduler: Dispatches to node with lowest current CPU / queue load.
3. FixedThresholdScheduler: Static rules (e.g. CPU > 80% or Queue > 3 triggers reroute, else first node).
4. ProposedRiskAwareScheduler: Multi-action orchestrator with risk scoring, model switching, safe migration, replication & cloud fallback.
"""

from typing import Dict, List, Optional, Tuple, Any
from orchestrator.task_manager.models import (
    InferenceTask,
    EdgeNodeTelemetry,
    OrchestratorDecision,
    RecoveryAction,
    SchedulingAlgorithm
)
from orchestrator.decision_engine.multi_action import MultiActionDecisionEngine
from orchestrator.model_manager.registry import ModelRegistry

class BaseScheduler:
    def __init__(self, algorithm: SchedulingAlgorithm):
        self.algorithm = algorithm

    def schedule(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        model_registry: ModelRegistry
    ) -> OrchestratorDecision:
        raise NotImplementedError()

class RoundRobinScheduler(BaseScheduler):
    def __init__(self):
        super().__init__(SchedulingAlgorithm.ROUND_ROBIN)
        self._counter = 0

    def reset(self):
        self._counter = 0

    def schedule(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        model_registry: ModelRegistry
    ) -> OrchestratorDecision:
        nodes = sorted(
            nid for nid, t in telemetries.items()
            if nid in node_tiers and t.is_available
        )
        if not nodes:
            # Fallback if no available nodes
            return OrchestratorDecision(
                task_id=task.task_id,
                action=RecoveryAction.CLOUD_FALLBACK,
                target_node_id="cloud-worker-1",
                selected_model_id=task.model_id,
                rationale="RoundRobin: No available edge nodes."
            )
        
        selected_node = nodes[self._counter % len(nodes)]
        self._counter += 1
        
        return OrchestratorDecision(
            task_id=task.task_id,
            action=RecoveryAction.KEEP,
            target_node_id=selected_node,
            selected_model_id=task.model_id,
            rationale=f"RoundRobin: Circular assignment index {self._counter} -> {selected_node}."
        )

class LeastLoadedScheduler(BaseScheduler):
    def __init__(self):
        super().__init__(SchedulingAlgorithm.LEAST_LOADED)

    def schedule(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        model_registry: ModelRegistry
    ) -> OrchestratorDecision:
        available_nodes = [
            nid for nid, t in telemetries.items()
            if nid in node_tiers and t.is_available
        ]
        if not available_nodes:
            return OrchestratorDecision(
                task_id=task.task_id,
                action=RecoveryAction.CLOUD_FALLBACK,
                target_node_id="cloud-worker-1",
                selected_model_id=task.model_id,
                rationale="LeastLoaded: No available edge nodes."
            )

        # Sort by active queue length, then by CPU utilization, then node_id
        available_nodes.sort(key=lambda nid: (telemetries[nid].queue_length, telemetries[nid].cpu_percent, nid))
        selected_node = available_nodes[0]
        telem = telemetries[selected_node]

        return OrchestratorDecision(
            task_id=task.task_id,
            action=RecoveryAction.KEEP,
            target_node_id=selected_node,
            selected_model_id=task.model_id,
            rationale=f"LeastLoaded: Node {selected_node} has lowest load (queue: {telem.queue_length}, cpu: {telem.cpu_percent:.1f}%)."
        )

class FixedThresholdScheduler(BaseScheduler):
    def __init__(self, cpu_threshold: float = 80.0, queue_threshold: int = 3):
        super().__init__(SchedulingAlgorithm.FIXED_THRESHOLD)
        self.cpu_threshold = cpu_threshold
        self.queue_threshold = queue_threshold

    def schedule(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        model_registry: ModelRegistry
    ) -> OrchestratorDecision:
        for nid in sorted(node_tiers):
            telem = telemetries.get(nid)
            if telem is None or not telem.is_available:
                continue
            if telem.cpu_percent < self.cpu_threshold and telem.queue_length < self.queue_threshold:
                return OrchestratorDecision(
                    task_id=task.task_id,
                    action=RecoveryAction.KEEP,
                    target_node_id=nid,
                    selected_model_id=task.model_id,
                    rationale=f"FixedThreshold: Node {nid} is below thresholds (CPU: {telem.cpu_percent:.1f}% < {self.cpu_threshold}%, Queue: {telem.queue_length} < {self.queue_threshold})."
                )

        # If all nodes exceed threshold, pick the one with lowest CPU
        available = sorted(
            nid for nid, t in telemetries.items()
            if nid in node_tiers and t.is_available
        )
        if available:
            available.sort(key=lambda nid: (telemetries[nid].cpu_percent, nid))
            best = available[0]
            return OrchestratorDecision(
                task_id=task.task_id,
                action=RecoveryAction.KEEP,
                target_node_id=best,
                selected_model_id=task.model_id,
                rationale=f"FixedThreshold: All nodes exceeded threshold! Fallback to lowest CPU node {best}."
            )

        return OrchestratorDecision(
            task_id=task.task_id,
            action=RecoveryAction.CLOUD_FALLBACK,
            target_node_id="cloud-worker-1",
            selected_model_id=task.model_id,
            rationale="FixedThreshold: No operational nodes, fallback to cloud."
        )

class ProposedRiskAwareScheduler(BaseScheduler):
    def __init__(self, decision_engine: MultiActionDecisionEngine):
        super().__init__(SchedulingAlgorithm.PROPOSED_RISK_AWARE)
        self.engine = decision_engine

    def schedule(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        model_registry: ModelRegistry,
        cloud_worker: Optional[EdgeNodeTelemetry] = None
    ) -> OrchestratorDecision:
        return self.engine.decide(task, telemetries, cloud_worker, node_tiers)
