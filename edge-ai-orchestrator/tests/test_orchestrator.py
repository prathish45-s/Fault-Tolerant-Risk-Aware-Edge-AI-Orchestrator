"""
Comprehensive Unit & Integration Test Suite.
Validates all 8 scenarios specified in Section 7 of the research prompt.
"""

import unittest
import time
import sys
import os
import tempfile

# Ensure package root is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from orchestrator.task_manager.models import (
    InferenceTask,
    TaskStatus,
    EdgeNodeTelemetry,
    RecoveryAction,
    RiskCategory,
    SchedulingAlgorithm
)
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.risk_engine.risk_scorer import RiskEngine
from orchestrator.decision_engine.multi_action import MultiActionDecisionEngine
from orchestrator.task_manager.queue import TaskManager
from orchestrator.monitoring.heartbeat import NodeMonitor
from orchestrator.recovery.coordinator import RecoveryCoordinator
from orchestrator.api.app import OrchestratorService

class TestEdgeAIOrchestrator(unittest.TestCase):
    def setUp(self):
        self._db_dir = tempfile.TemporaryDirectory(prefix="edge-orchestrator-tests-")
        self.service = OrchestratorService(db_path=os.path.join(self._db_dir.name, "test.db"))
        # Deterministic in-memory fixtures for unit tests only. Production startup
        # remains empty until real agents register.
        for node_id, tier, cpu, ram, total in (
            ("edge-node-1", "low", 25.0, 700.0, 2048.0),
            ("edge-node-2", "medium", 22.0, 1400.0, 4096.0),
            ("edge-node-3", "high", 18.0, 2800.0, 8192.0),
        ):
            self.service.node_tiers[node_id] = tier
            self.service.node_monitor.register_node(EdgeNodeTelemetry(
                node_id=node_id, cpu_percent=cpu, ram_used_mb=ram,
                ram_total_mb=total, ram_percent=ram / total * 100,
                telemetry_source="unit_test_fixture"
            ))

    def tearDown(self):
        self._db_dir.cleanup()

    def test_initial_placement_prefers_feasible_node_over_higher_utility(self):
        engine = self.service.decision_engine
        task = InferenceTask(task_id="placement", deadline_ms=500,
                             min_accuracy_pct=50, model_id="mobilenet_v3_small")
        nodes = {
            name: EdgeNodeTelemetry(node_id=name, cpu_percent=cpu, ram_used_mb=0,
                                    ram_total_mb=ram, ram_percent=0, network_latency_ms=delay)
            for name, cpu, ram, delay in [
                ("small", 1, 1, 1), ("late", 1, 2048, 501), ("fits", 45, 2048, 10)
            ]
        }
        decision = engine.decide(task, nodes, node_tiers={n: "low" for n in nodes})
        self.assertEqual(decision.target_node_id, "fits")

    def test_busy_worker_switches_only_if_accuracy_allows(self):
        engine = self.service.decision_engine
        nodes = {"low": EdgeNodeTelemetry(node_id="low", queue_length=1, network_latency_ms=10)}
        heavy = engine.model_registry.get_model("resnet18")
        light = engine.model_registry.get_model("mobilenet_v3_small")
        budget = 10 + 1.5 * heavy.expected_latency_ms["low"] + 0.5 * light.expected_latency_ms["low"]
        task = InferenceTask(deadline_ms=budget, min_accuracy_pct=light.top1_accuracy_pct)
        decision = engine.decide(task, nodes, node_tiers={"low": "low"})
        self.assertEqual(decision.selected_model_id, light.id)
        task.min_accuracy_pct = heavy.top1_accuracy_pct
        decision = engine.decide(task, nodes, node_tiers={"low": "low"})
        self.assertEqual(decision.selected_model_id, heavy.id)

    def test_batch_recovery_reserves_slots_without_altering_heartbeats(self):
        for i in range(6):
            task = InferenceTask(task_id=f"retry-{i}", assigned_node_id="edge-node-3",
                                 deadline_ms=500, status=TaskStatus.RUNNING)
            self.service.task_manager.submit_task(task)
            self.service.task_manager.transition_status(task.task_id, TaskStatus.RUNNING,
                                                        assigned_node_id="edge-node-3")
        self.service.node_monitor.inject_fault("edge-node-3", "stop_node")
        decisions = self.service.recovery_coordinator.check_and_recover(self.service.node_tiers)
        self.assertEqual(len(decisions), 6)
        self.assertEqual({d.target_node_id for d in decisions}, {"edge-node-1", "edge-node-2"})
        for node in self.service.node_monitor.get_all_telemetries().values():
            self.assertEqual(node.queue_length, 0)

    def test_scenario_1_healthy_node_assignment(self):
        """
        Scenario 1:
        All nodes are healthy. Submit an image-classification task and verify that
        it is assigned to a suitable device.
        """
        task = InferenceTask(
            task_id="task-sc1-001",
            deadline_ms=250.0,
            min_accuracy_pct=65.0,
            model_id="mobilenet_v3_small"
        )
        task_scheduled, decision = self.service.submit_and_schedule(
            task, algorithm=SchedulingAlgorithm.PROPOSED_RISK_AWARE
        )

        self.assertIsNotNone(task_scheduled.assigned_node_id)
        self.assertIn(task_scheduled.assigned_node_id, ["edge-node-1", "edge-node-2", "edge-node-3"])
        self.assertEqual(decision.action, RecoveryAction.KEEP)
        self.assertEqual(task_scheduled.status, TaskStatus.SCHEDULED)

    def test_scenario_2_cpu_overload_detection(self):
        """
        Scenario 2:
        Increase CPU utilization on one node. Verify that the orchestrator detects
        overload and chooses an appropriate action.
        """
        # Overload edge-node-1
        self.service.node_monitor.inject_fault("edge-node-1", "cpu_overload", {"cpu_percent": 96.0})
        
        telems = self.service.node_monitor.get_all_telemetries()
        risk = self.service.risk_engine.evaluate_node(telems["edge-node-1"])
        
        # Verify risk score escalated
        self.assertGreaterEqual(risk.risk_score, 0.70)
        self.assertIn(risk.category, [RiskCategory.HIGH, RiskCategory.CRITICAL])
        self.assertTrue(any("CPU" in f for f in risk.contributing_factors))

        # A task previously assigned to edge-node-1 should trigger proactive migration
        task = InferenceTask(
            task_id="task-sc2-001",
            deadline_ms=200.0,
            min_accuracy_pct=65.0,
            model_id="mobilenet_v3_small",
            assigned_node_id="edge-node-1"
        )
        decision = self.service.decision_engine.decide(
            task, telems, self.service.node_monitor.cloud_worker, self.service.node_tiers
        )
        self.assertIn(decision.action, [RecoveryAction.MIGRATE, RecoveryAction.REPLICATE])
        self.assertNotEqual(decision.target_node_id, "edge-node-1")

    def test_scenario_3_memory_usage_risk_escalation(self):
        """
        Scenario 3:
        Increase memory usage. Verify that the risk score changes.
        """
        telem_normal = EdgeNodeTelemetry(
            node_id="test-node",
            cpu_percent=20.0,
            ram_percent=25.0,
            ram_used_mb=1024.0,
            ram_total_mb=4096.0
        )
        risk_normal = self.service.risk_engine.evaluate_node(telem_normal)

        # High RAM
        telem_stressed = EdgeNodeTelemetry(
            node_id="test-node",
            cpu_percent=20.0,
            ram_percent=92.0,
            ram_trend=8.5,
            ram_used_mb=3768.0,
            ram_total_mb=4096.0
        )
        risk_stressed = self.service.risk_engine.evaluate_node(telem_stressed)

        self.assertGreater(risk_stressed.risk_score, risk_normal.risk_score)
        self.assertTrue(any("Memory" in f or "RAM" in f for f in risk_stressed.contributing_factors))

    def test_scenario_4_node_stop_heartbeat_timeout_recovery(self):
        """
        Scenario 4:
        Stop one edge agent. Verify heartbeat timeout, failure detection, task recovery and reassignment.
        """
        # Register and place task on edge-node-2
        task = InferenceTask(
            task_id="task-sc4-001",
            deadline_ms=300.0,
            min_accuracy_pct=65.0,
            model_id="mobilenet_v3_small",
            assigned_node_id="edge-node-2",
            status=TaskStatus.RUNNING
        )
        self.service.task_manager.submit_task(task)
        self.service.task_manager.transition_status(task.task_id, TaskStatus.RUNNING, assigned_node_id="edge-node-2")

        # Stop edge-node-2
        self.service.node_monitor.inject_fault("edge-node-2", "stop_node")

        # Trigger recovery sweep
        decisions = self.service.recovery_coordinator.check_and_recover(self.service.node_tiers)
        
        self.assertTrue(len(decisions) >= 1)
        recovered_task = self.service.task_manager.get_task("task-sc4-001")
        self.assertIsNotNone(recovered_task)
        self.assertEqual(recovered_task.status, TaskStatus.SCHEDULED)
        self.assertNotEqual(recovered_task.assigned_node_id, "edge-node-2")
        self.assertGreater(recovered_task.migration_count, 0)

    def test_scenario_5_deadline_model_switching(self):
        """
        Scenario 5:
        Set a deadline between the registry's measured model latency profiles and
        verify that a feasible faster model is selected.
        """
        profiles = [
            self.service.model_registry.get_model(model_id)
            for model_id in ("mobilenet_v3_small", "resnet18")
        ]
        faster, slower = sorted(
            profiles, key=lambda profile: profile.expected_latency_ms["low"]
        )
        self.assertLess(
            faster.expected_latency_ms["low"],
            slower.expected_latency_ms["low"],
        )
        deadline = (
            faster.expected_latency_ms["low"]
            + slower.expected_latency_ms["low"]
        ) / 2.0
        task = InferenceTask(
            task_id="task-sc5-001",
            deadline_ms=deadline,
            min_accuracy_pct=0.0,
            model_id=slower.id,
            assigned_node_id="edge-node-1"
        )
        telems = self.service.node_monitor.get_all_telemetries()
        decision = self.service.decision_engine.decide(
            task, telems, self.service.node_monitor.cloud_worker, self.service.node_tiers
        )

        self.assertEqual(decision.action, RecoveryAction.SWITCH_MODEL)
        self.assertEqual(decision.selected_model_id, faster.id)
        self.assertIn("Switched to lighter model", decision.rationale)

    def test_scenario_6_unavailable_devices_cloud_fallback(self):
        """
        Scenario 6:
        Make all edge devices unavailable. Verify simulated cloud fallback.
        """
        for nid in ["edge-node-1", "edge-node-2", "edge-node-3"]:
            self.service.node_monitor.inject_fault(nid, "stop_node")

        task = InferenceTask(
            task_id="task-sc6-001",
            deadline_ms=250.0,
            min_accuracy_pct=65.0,
            model_id="mobilenet_v3_small"
        )
        _, decision = self.service.submit_and_schedule(
            task, algorithm=SchedulingAlgorithm.PROPOSED_RISK_AWARE
        )

        self.assertEqual(decision.action, RecoveryAction.CLOUD_FALLBACK)
        self.assertEqual(decision.target_node_id, "cloud-worker-1")
        self.assertIn("Cloud", decision.rationale)

    def test_scenario_7_task_replication_and_duplicate_prevention(self):
        """
        Scenario 7:
        Enable task replication. Verify that duplicate results are not incorrectly counted as multiple successful tasks.
        """
        task = InferenceTask(
            task_id="task-sc7-replicated",
            deadline_ms=200.0,
            min_accuracy_pct=75.0,
            model_id="mobilenet_v3_small",
            replicated=True,
            target_replicas=["edge-node-2", "edge-node-3"]
        )
        self.service.task_manager.submit_task(task)

        # Replica 1 on edge-node-2 finishes first
        accepted_1, t1, reason_1 = self.service.task_manager.claim_completion(
            task_id=task.task_id,
            node_id="edge-node-2",
            execution_time_ms=42.0,
            accuracy_pct=72.0,
            predicted_label="autonomous_vehicle",
            confidence=0.91,
            energy_joules=0.45
        )
        self.assertTrue(accepted_1)
        self.assertEqual(reason_1, "ACCEPTED")
        self.assertEqual(t1.status, TaskStatus.COMPLETED)

        # Replica 2 on edge-node-3 finishes 10ms later
        accepted_2, t2, reason_2 = self.service.task_manager.claim_completion(
            task_id=task.task_id,
            node_id="edge-node-3",
            execution_time_ms=48.0,
            accuracy_pct=74.0,
            predicted_label="autonomous_vehicle",
            confidence=0.93,
            energy_joules=0.55
        )
        # Duplicate must be suppressed!
        self.assertFalse(accepted_2)
        self.assertIn("DUPLICATE_SUPPRESSED", reason_2)

        # Verify only 1 completed task exists
        completed_tasks = self.service.task_manager.list_tasks(TaskStatus.COMPLETED)
        self.assertEqual(len(completed_tasks), 1)

    def test_scenario_8_restore_failed_device_re_registration(self):
        """
        Scenario 8:
        Restore a failed device. Verify that the device can re-register and become available.
        """
        # Stop node 1
        self.service.node_monitor.inject_fault("edge-node-1", "stop_node")
        telems = self.service.node_monitor.get_all_telemetries()
        self.assertFalse(telems["edge-node-1"].is_available)

        # Restore node 1
        self.service.node_monitor.restart_node("edge-node-1")
        telems_after = self.service.node_monitor.get_all_telemetries()
        self.assertTrue(telems_after["edge-node-1"].is_available)
        self.assertIsNone(telems_after["edge-node-1"].injected_fault)

        # Node should now be eligible for new task assignments
        task = InferenceTask(
            task_id="task-sc8-001",
            deadline_ms=400.0,
            min_accuracy_pct=60.0,
            model_id="mobilenet_v3_small"
        )
        task_sched, dec = self.service.submit_and_schedule(task, algorithm=SchedulingAlgorithm.PROPOSED_RISK_AWARE)
        self.assertIsNotNone(task_sched.assigned_node_id)

if __name__ == "__main__":
    unittest.main()
