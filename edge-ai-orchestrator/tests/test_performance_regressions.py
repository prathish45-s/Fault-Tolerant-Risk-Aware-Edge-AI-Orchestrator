"""Targeted tests for the latency and recovery improvements."""

from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edge_agents.agent.node_agent import EdgeNodeAgent
from orchestrator.decision_engine.multi_action import MultiActionDecisionEngine
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.monitoring.heartbeat import NodeMonitor
from orchestrator.risk_engine.risk_scorer import RiskEngine
from orchestrator.task_manager.models import EdgeNodeTelemetry, InferenceTask


def test_feasible_requested_light_model_is_not_upgraded():
    registry = ModelRegistry()
    engine = MultiActionDecisionEngine(registry, RiskEngine())
    small = registry.get_model("mobilenet_v3_small")
    task = InferenceTask(model_id=small.id, deadline_ms=2000, min_accuracy_pct=small.top1_accuracy_pct)
    node = EdgeNodeTelemetry(node_id="node", cpu_percent=0, ram_used_mb=0, ram_total_mb=4096,
                             ram_percent=0, network_latency_ms=10)
    decision = engine.decide(task, {"node": node}, node_tiers={"node": "low"})
    assert decision.selected_model_id == small.id


def test_telemetry_does_not_hold_inference_queue_lock():
    agent = EdgeNodeAgent("node", "node", "low")
    measurement = EdgeNodeTelemetry(node_id="node")

    def collect(**_):
        assert agent._lock.acquire(blocking=False)
        agent._lock.release()
        return measurement

    with patch.object(agent.collector, "collect", side_effect=collect):
        assert agent.get_telemetry() is measurement


def test_queue_prioritizes_earliest_absolute_deadline():
    agent = EdgeNodeAgent("node", "node", "low")
    first = InferenceTask(task_id="first", created_at=100.0, deadline_ms=900)
    urgent = InferenceTask(task_id="urgent", created_at=100.1, deadline_ms=200)
    agent.enqueue_task(first)
    agent.enqueue_task(urgent)
    with agent._queue_cv:
        assert agent._pop_next_task().task_id == "urgent"
        assert agent._pop_next_task().task_id == "first"


def test_fast_recovery_profile_allows_measured_slow_network():
    monitor = NodeMonitor(heartbeat_timeout_seconds=1.5)
    fast = EdgeNodeTelemetry(node_id="fast", network_latency_ms=10)
    slow = EdgeNodeTelemetry(node_id="slow", network_latency_ms=800)
    monitor.register_node(fast)
    monitor.register_node(slow)
    fast.last_heartbeat = slow.last_heartbeat = time.time() - 2.0
    assert monitor.check_heartbeat_timeouts() == ["fast"]
    assert not fast.is_available and slow.is_available
