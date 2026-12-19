"""
Multi-Action Decision Engine.
Autonomous decision maker for continuous AI inference across resource-constrained edge environments.

Evaluates 5 actions:
1. KEEP: Keep task on assigned device.
2. MIGRATE: Reassign task to a healthy node.
3. SWITCH_MODEL: Change model profile (lighter or more capable) to satisfy SLA deadline or memory.
4. REPLICATE: Replicate across two devices for fault tolerance (first result wins, duplicate suppressed).
5. CLOUD_FALLBACK: Route to cloud worker when all edge nodes are insufficient or critical.
"""

from typing import Dict, List, Optional, Tuple, Any
import time
from orchestrator.task_manager.models import (
    InferenceTask,
    EdgeNodeTelemetry,
    RecoveryAction,
    OrchestratorDecision,
    RiskCategory,
    RiskAssessment
)
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.risk_engine.risk_scorer import RiskEngine

class MultiActionDecisionEngine:
    def __init__(
        self,
        model_registry: ModelRegistry,
        risk_engine: RiskEngine,
        config: Optional[Dict[str, Any]] = None
    ):
        self.model_registry = model_registry
        self.risk_engine = risk_engine
        self.config = config or {}
        
        self.sla = self.config.get("sla_constraints", {
            "max_allowed_risk_score": 0.75,
            "max_queue_wait_ms": 300.0,
            "heartbeat_timeout_seconds": 6.0,
            "task_execution_timeout_seconds": 15.0,
            "max_retries": 3,
            "migration_penalty_ms": 40.0,
            "replication_threshold_risk": 0.65
        })
        
        self.weights = self.config.get("weights", {
            "risk_score_weight": 0.30,
            "latency_margin_weight": 0.25,
            "accuracy_satisfaction_weight": 0.20,
            "resource_headroom_weight": 0.15,
            "energy_cost_weight": 0.10
        })

    def decide(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        cloud_worker: Optional[EdgeNodeTelemetry] = None,
        node_tiers: Optional[Dict[str, str]] = None
    ) -> OrchestratorDecision:
        """
        Determines the optimal recovery action and target node/model for an inference task.
        """
        node_tiers = node_tiers or {"edge-node-1": "low", "edge-node-2": "medium", "edge-node-3": "high"}
        
        # 1. Assess current assignment
        curr_node_id = task.assigned_node_id
        curr_telemetry = telemetries.get(curr_node_id) if curr_node_id else None
        
        # Assess risk on all edge nodes
        risk_assessments: Dict[str, RiskAssessment] = {}
        for nid, telem in telemetries.items():
            risk_assessments[nid] = self.risk_engine.evaluate_node(telem)

        # Retrieve current model
        current_model = self.model_registry.get_model(task.model_id)
        if not current_model:
            task.model_id = "mobilenet_v3_small"
            current_model = self.model_registry.get_model("mobilenet_v3_small")

        # -------------------------------------------------------------
        # STEP A: Initial Placement (if unassigned or newly scheduled)
        # -------------------------------------------------------------
        if not curr_node_id or curr_node_id not in telemetries:
            return self._decide_initial_placement(task, telemetries, cloud_worker, node_tiers, risk_assessments)

        # Current node risk and health
        curr_risk = risk_assessments[curr_node_id]
        curr_tier = node_tiers.get(curr_node_id, "low")
        available_ram = max(0.0, curr_telemetry.ram_total_mb - curr_telemetry.ram_used_mb)
        
        expected_lat = current_model.expected_latency_ms.get(curr_tier, 999.0) if current_model else 999.0
        total_predicted_lat = expected_lat + curr_telemetry.network_latency_ms

        # -------------------------------------------------------------
        # STEP B: Check for Device Failure / Offline
        # -------------------------------------------------------------
        if not curr_telemetry.is_available or curr_risk.category == RiskCategory.CRITICAL:
            # Need migration or cloud fallback
            healthy_alternatives = [
                nid for nid, r in risk_assessments.items()
                if nid in node_tiers
                and nid != curr_node_id
                and telemetries[nid].is_available
                and r.category != RiskCategory.CRITICAL
            ]
            if healthy_alternatives:
                # Pick best alternative node
                ranked = self._rank_nodes_for_task(
                    task, healthy_alternatives, telemetries, node_tiers, risk_assessments
                )
                best_target, replacement = self._select_placement(
                    task, ranked, telemetries, node_tiers
                )
                return OrchestratorDecision(
                    task_id=task.task_id,
                    action=RecoveryAction.MIGRATE,
                    source_node_id=curr_node_id,
                    target_node_id=best_target,
                    selected_model_id=replacement,
                    risk_score_at_decision=curr_risk.risk_score,
                    rationale=f"Current node {curr_node_id} is unavailable or in CRITICAL state ({curr_risk.risk_score:.2f}). Migrating task to healthy node {best_target}."
                )
            else:
                # All edge nodes unavailable/critical -> CLOUD_FALLBACK
                return OrchestratorDecision(
                    task_id=task.task_id,
                    action=RecoveryAction.CLOUD_FALLBACK,
                    source_node_id=curr_node_id,
                    target_node_id=cloud_worker.node_id if cloud_worker else "cloud-worker-1",
                    selected_model_id=task.model_id,
                    risk_score_at_decision=curr_risk.risk_score,
                    rationale=f"All edge devices are unavailable or at CRITICAL risk. Dispatched to Cloud Fallback Worker to guarantee zero task drop."
                )

        # -------------------------------------------------------------
        # STEP C: Check Deadline Feasibility on Current Node
        # -------------------------------------------------------------
        # If task deadline is violated by current model on this device
        if total_predicted_lat > task.deadline_ms:
            # Check if switching to a lighter model on THIS node resolves the SLA violation
            feasible_models = self.model_registry.find_feasible_models(
                node_tier=curr_tier,
                available_ram_mb=available_ram,
                deadline_ms=task.deadline_ms - curr_telemetry.network_latency_ms,
                min_accuracy_pct=task.min_accuracy_pct
            )
            if feasible_models:
                # Found faster model that meets accuracy & deadline!
                best_new_model = feasible_models[0]
                if best_new_model.id != current_model.id:
                    return OrchestratorDecision(
                        task_id=task.task_id,
                        action=RecoveryAction.SWITCH_MODEL,
                        source_node_id=curr_node_id,
                        target_node_id=curr_node_id,
                        selected_model_id=best_new_model.id,
                        risk_score_at_decision=curr_risk.risk_score,
                        rationale=f"Current model '{current_model.name}' expected latency ({total_predicted_lat:.1f}ms) exceeds task deadline ({task.deadline_ms}ms). Switched to lighter model '{best_new_model.name}' ({best_new_model.expected_latency_ms.get(curr_tier):.1f}ms) meeting min accuracy ({best_new_model.top1_accuracy_pct}%)."
                    )
            
            # If no model can meet deadline on this node, check if another higher-tier node can
            healthy_alternatives = [
                nid for nid, r in risk_assessments.items()
                if nid in node_tiers
                and nid != curr_node_id
                and telemetries[nid].is_available
                and r.risk_score < 0.60
            ]
            for alt_id in healthy_alternatives:
                alt_tier = node_tiers.get(alt_id, "low")
                alt_telem = telemetries[alt_id]
                alt_lat = (current_model.expected_latency_ms.get(alt_tier, 999.0) + 
                           alt_telem.network_latency_ms + self.sla["migration_penalty_ms"])
                if alt_lat <= task.deadline_ms:
                    return OrchestratorDecision(
                        task_id=task.task_id,
                        action=RecoveryAction.MIGRATE,
                        source_node_id=curr_node_id,
                        target_node_id=alt_id,
                        selected_model_id=task.model_id,
                        risk_score_at_decision=curr_risk.risk_score,
                        rationale=f"Task deadline {task.deadline_ms}ms impossible on {curr_tier}-tier node ({total_predicted_lat:.1f}ms). Migrated to faster {alt_tier}-tier node {alt_id}."
                    )
            
            # If no edge node can meet deadline, route to cloud fallback
            return OrchestratorDecision(
                task_id=task.task_id,
                action=RecoveryAction.CLOUD_FALLBACK,
                source_node_id=curr_node_id,
                target_node_id=cloud_worker.node_id if cloud_worker else "cloud-worker-1",
                selected_model_id="resnet18",
                risk_score_at_decision=curr_risk.risk_score,
                rationale=f"Tight deadline ({task.deadline_ms}ms) unreachable by constrained edge devices. Offloaded to high-performance Cloud Worker."
            )

        # -------------------------------------------------------------
        # STEP D: Elevated Risk & Overload Evaluation
        # -------------------------------------------------------------
        if curr_risk.risk_score >= self.sla["max_allowed_risk_score"] or curr_risk.category == RiskCategory.HIGH:
            # Overloaded node. Should we MIGRATE or REPLICATE?
            healthy_alternatives = [
                nid for nid, r in risk_assessments.items()
                if nid in node_tiers
                and nid != curr_node_id
                and telemetries[nid].is_available
                and r.risk_score < self.sla["max_allowed_risk_score"]
            ]
            
            if healthy_alternatives:
                best_target = self._rank_nodes_for_task(task, healthy_alternatives, telemetries, node_tiers, risk_assessments)[0]
                
                # Check replication condition: if task is high-priority or node is in precarious state
                if (curr_risk.risk_score >= self.sla["replication_threshold_risk"] and 
                    task.min_accuracy_pct >= 70.0 and not task.replicated):
                    return OrchestratorDecision(
                        task_id=task.task_id,
                        action=RecoveryAction.REPLICATE,
                        source_node_id=curr_node_id,
                        target_node_id=best_target,
                        selected_model_id=task.model_id,
                        risk_score_at_decision=curr_risk.risk_score,
                        rationale=f"Node {curr_node_id} risk is HIGH ({curr_risk.risk_score:.2f}) for high-accuracy task. Replicating execution to {best_target} to ensure prompt completion; first successful inference wins."
                    )
                
                return OrchestratorDecision(
                    task_id=task.task_id,
                    action=RecoveryAction.MIGRATE,
                    source_node_id=curr_node_id,
                    target_node_id=best_target,
                    selected_model_id=task.model_id,
                    risk_score_at_decision=curr_risk.risk_score,
                    rationale=f"Risk on node {curr_node_id} is elevated ({curr_risk.risk_score:.2f}, factors: {', '.join(curr_risk.contributing_factors[:2])}). Proactively migrating to healthy node {best_target}."
                )

        # -------------------------------------------------------------
        # STEP E: Default Nominal State -> KEEP
        # -------------------------------------------------------------
        return OrchestratorDecision(
            task_id=task.task_id,
            action=RecoveryAction.KEEP,
            source_node_id=curr_node_id,
            target_node_id=curr_node_id,
            selected_model_id=task.model_id,
            risk_score_at_decision=curr_risk.risk_score,
            rationale=f"Node {curr_node_id} is healthy (risk {curr_risk.risk_score:.2f}, {curr_risk.category.value}). SLA deadline {task.deadline_ms}ms satisfied by '{current_model.name}' ({total_predicted_lat:.1f}ms). Execution maintained on node."
        )

    def _decide_initial_placement(
        self,
        task: InferenceTask,
        telemetries: Dict[str, EdgeNodeTelemetry],
        cloud_worker: Optional[EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        risk_assessments: Dict[str, RiskAssessment]
    ) -> OrchestratorDecision:
        available_nodes = [
            nid for nid, t in telemetries.items()
            if nid in node_tiers
            and t.is_available
            and risk_assessments[nid].category != RiskCategory.CRITICAL
        ]
        
        if not available_nodes:
            return OrchestratorDecision(
                task_id=task.task_id,
                action=RecoveryAction.CLOUD_FALLBACK,
                source_node_id=None,
                target_node_id=cloud_worker.node_id if cloud_worker else "cloud-worker-1",
                selected_model_id=task.model_id,
                risk_score_at_decision=1.0,
                rationale="Zero edge nodes available for initial placement. Falling back to Cloud Worker."
            )

        ranked = self._rank_nodes_for_task(task, available_nodes, telemetries, node_tiers, risk_assessments)
        chosen_node, selected_model_id = self._select_placement(
            task, ranked, telemetries, node_tiers
        )
        chosen_tier = node_tiers[chosen_node]

        return OrchestratorDecision(
            task_id=task.task_id,
            action=RecoveryAction.KEEP,
            source_node_id=None,
            target_node_id=chosen_node,
            selected_model_id=selected_model_id,
            risk_score_at_decision=risk_assessments[chosen_node].risk_score,
            rationale=f"Optimal initial placement on {chosen_node} ({chosen_tier}-tier, risk {risk_assessments[chosen_node].risk_score:.2f}) with model '{selected_model_id}'."
        )

    def _queue_delay_ms(self, node: EdgeNodeTelemetry, tier: str) -> float:
        # One serial inference worker per node. Pending counts can already include
        # the running task. Use a conservative service time for unknown queue mixes.
        depth = max(node.queue_length, node.active_tasks, 0)
        if not depth:
            return 0.0
        service_ms = max(
            (model.expected_latency_ms.get(tier, 150.0)
             for model in self.model_registry.list_models()
             if model.id in {"mobilenet_v3_small", "resnet18"}),
            default=150.0,
        )
        return depth * service_ms

    def _select_placement(self, task, ranked, telemetries, node_tiers) -> Tuple[str, str]:
        # Prefer feasible pairs. If all deadlines are out of reach, choose the
        # earliest estimated finish among models meeting memory and accuracy.
        fastest = None
        ram_only = None
        remaining_ms = max(0.0, task.deadline_ms - (time.time() - task.created_at) * 1000.0)
        for nid in ranked:
            node = telemetries[nid]
            tier = node_tiers[nid]
            free = max(0.0, node.ram_total_mb - node.ram_used_mb)
            delay = node.network_latency_ms + self._queue_delay_ms(node, tier)
            models = self.model_registry.find_feasible_models(
                tier, free, float("inf"), 0.0
            )
            # Preserve the requested architecture when it fits. The registry's
            # accuracy order is still used for alternatives if a switch is needed.
            models.sort(key=lambda model: model.id != task.model_id)
            for model in models:
                finish = delay + model.expected_latency_ms.get(tier, 999.0)
                if ram_only is None or finish < ram_only[0]:
                    ram_only = (finish, nid, model.id)
                if model.top1_accuracy_pct < task.min_accuracy_pct:
                    continue
                if finish <= remaining_ms:
                    return nid, model.id
                if fastest is None or finish < fastest[0]:
                    fastest = (finish, nid, model.id)
        fallback = fastest or ram_only
        if fallback:
            return fallback[1], fallback[2]
        return ranked[0], task.model_id

    def _rank_nodes_for_task(
        self,
        task: InferenceTask,
        candidate_ids: List[str],
        telemetries: Dict[str, EdgeNodeTelemetry],
        node_tiers: Dict[str, str],
        risk_assessments: Dict[str, RiskAssessment]
    ) -> List[str]:
        scores: List[Tuple[float, str]] = []
        candidate_ids = [
            node_id for node_id in candidate_ids
            if node_id in node_tiers and node_id in telemetries
        ]
        
        for nid in candidate_ids:
            telem = telemetries[nid]
            risk = risk_assessments[nid]
            tier = node_tiers.get(nid, "low")
            
            # Composite utility score (higher is better)
            # 1. Risk penalty (0 to 1) -> 1 - risk
            risk_term = (1.0 - risk.risk_score) * self.weights.get("risk_score_weight", 0.30)
            
            # 2. Resource headroom
            cpu_headroom = max(0.0, (100.0 - telem.cpu_percent) / 100.0)
            ram_headroom = max(0.0, (100.0 - telem.ram_percent) / 100.0)
            resource_term = ((cpu_headroom + ram_headroom) / 2.0) * self.weights.get("resource_headroom_weight", 0.15)
            
            # 3. Latency margin
            model = self.model_registry.get_model(task.model_id)
            exp_lat = model.expected_latency_ms.get(tier, 150.0) if model else 150.0
            total_lat = exp_lat + telem.network_latency_ms + self._queue_delay_ms(telem, tier)
            latency_margin = max(0.0, min(1.0, (task.deadline_ms - total_lat) / max(1.0, task.deadline_ms)))
            latency_term = latency_margin * self.weights.get("latency_margin_weight", 0.25)
            
            # 4. Energy proxy
            battery_term = (telem.battery_percent / 100.0) * self.weights.get("energy_cost_weight", 0.10)
            
            # 5. Queue penalty
            queue_penalty = min(0.20, telem.queue_length * 0.04)

            utility = risk_term + resource_term + latency_term + battery_term - queue_penalty
            scores.append((utility, nid))

        scores.sort(key=lambda item: item[0], reverse=True)
        return [nid for _, nid in scores]
