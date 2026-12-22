"""Fixtures exercise the learning and reporting paths. No benchmark results are produced."""
import csv
import time
import json

import pytest
import torch

from experiments import experiment_framework as framework
from experiments.ddqn_report import METRICS, GUARDRAILS, render
from experiments.train_ddqn import double_targets, episode, fit, train
from orchestrator.api.app import OrchestratorService
from orchestrator.scheduler.ddqn import ACTIONS, DoubleDQNScheduler
from orchestrator.task_manager.models import EdgeNodeTelemetry, InferenceTask, RecoveryAction, SchedulingAlgorithm


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("EDGE_DDQN_POLICY", "collect")
    return OrchestratorService(db_path=str(tmp_path / "db.sqlite"))


def placement(service, nodes, **kwargs):
    scheduler = service.schedulers[SchedulingAlgorithm.DDQN_COLLECT]
    return scheduler.schedule(InferenceTask(**kwargs), {n.node_id: n for n in nodes},
                              service.node_tiers, service.model_registry)


def test_constraints_and_fallback(service):
    nodes = [EdgeNodeTelemetry("edge-node-1", is_available=False),
             EdgeNodeTelemetry("edge-node-2", cpu_percent=100),
             EdgeNodeTelemetry("edge-node-3", ram_total_mb=256.)]
    result = placement(service, nodes)
    assert result.policy_trace["mask"] == [False]*4 + [True, False]
    assert result.selected_model_id == "mobilenet_v3_small"
    result = placement(service, nodes, min_accuracy_pct=90.)
    assert result.action == RecoveryAction.CLOUD_FALLBACK
    assert result.policy_trace["index"] is None and not result.sla_feasibility
    nodes[0].is_available = True
    nodes[0].network_latency_ms = 1000
    assert placement(service, nodes).target_node_id == "edge-node-3"
    nodes[2].queue_length = 100
    result = placement(service, nodes, min_accuracy_pct=90)
    assert result.target_node_id == "edge-node-1"
    assert result.selected_model_id == "resnet18" and not result.sla_feasibility


def test_double_q_selection_and_terminal():
    online = lambda x: torch.tensor([[9., 4., 3.], [1., 2., 3.]])
    target = lambda x: torch.tensor([[10., 2., 8.], [10., 8., 9.]])
    masks = torch.tensor([[False, True, True], [False]*3])
    result = double_targets(online, target, torch.tensor([1., -2.]), None, masks, .5)
    assert result.tolist() == [2., -2.]


def make_record(service, scenario, seed):
    record = dict(run_row=dict(algorithm="DDQN_COLLECT", scenario=scenario, seed=seed),
                  task_rows=[], placements=[])
    nodes = [EdgeNodeTelemetry(n) for n in service.node_tiers]
    for i in range(12):
        tid = f"{scenario}-seed-{seed}-DDQN_COLLECT-uuid-task-{i:02d}"
        record["placements"].append(placement(service, nodes, task_id=tid).to_dict())
        record["task_rows"].append(dict(
            task_id=tid, sample_id="validation", algorithm="DDQN_COLLECT", completion_status="COMPLETED",
            result_accepted=True, inference_source="actual_neural_network", accuracy_result=100.,
            end_to_end_latency_ms=150., deadline_ms=300., recovery_attempt=False))
    return record


def test_training_gate_and_episode_boundaries(service):
    record = make_record(service, "S1", 1000)
    with pytest.raises(ValueError, match="Unexpected sample"):
        episode(record, {"test"})
    record["task_rows"][0].update(completion_status="FAILED", result_accepted=False)
    replay = episode(record, {"validation"})
    assert replay[0][2] == -2. and replay[1][2] == 1.25
    assert replay[0][3] == replay[1][0] and not any(replay[-1][-1])
    record["task_rows"][1]["inference_source"] = "simulated"
    with pytest.raises(ValueError, match="measured"):
        episode(record, {"validation"})
    with pytest.raises(ValueError):
        fit(replay)


def test_train_and_dispatch_frozen(service, tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.train_ddqn.ddqn_manifest", lambda split: [{"sample_id": split}])
    (tmp_path / "integrity_validation.json").write_text('{"status":"PASS"}')
    (tmp_path / "experiment_metadata.json").write_text('{"dataset_split":"validation","manifest_sha256":"fixture"}')
    (tmp_path / "checkpoints").mkdir()
    with (tmp_path / "checkpoints/completed_runs.jsonl").open("w") as f:
        for seed in framework.DDQN_SEEDS["ddqn_train"]:
            for scenario in framework.SCENARIOS:
                f.write(json.dumps(make_record(service, scenario, seed)) + "\n")
    path = tmp_path / "policy.pt"
    train(tmp_path, path)
    saved = torch.load(path, weights_only=True)
    assert saved["transitions"] == 600 and saved["updates"] == 500
    assert len(saved["action_counts"]) == len(ACTIONS)
    monkeypatch.setenv("EDGE_DDQN_POLICY", str(path))
    frozen = OrchestratorService(db_path=str(tmp_path / "eval.sqlite"))
    frozen._init_default_nodes()
    with pytest.raises(ValueError):
        frozen.submit_and_schedule(InferenceTask(), SchedulingAlgorithm.DDQN_COLLECT)
    task, decision = frozen.submit_and_schedule(InferenceTask(), SchedulingAlgorithm.RISK_AWARE_DDQN)
    assert task.algorithm.uses_risk_recovery and task.assigned_node_id in frozen.node_tiers
    assert decision.policy_trace["policy_sha256"] == frozen.policy_sha256
    assert all(not p.requires_grad for p in frozen.schedulers[task.algorithm].policy.parameters())
    saved["updates"] = 0
    torch.save(saved, path)
    with pytest.raises(ValueError):
        DoubleDQNScheduler(frozen.decision_engine, path)


def test_export_shapes_and_missing_recovery(tmp_path):
    rows = {(s, seed, alg): {col: "" if key == "recovery" else str(seed % 9 + j * (seed % 3))
                             for col, key, _ in METRICS + GUARDRAILS}
            for s in framework.SCENARIOS for seed in framework.DDQN_SEEDS["ddqn200"]
            for j, alg in enumerate(framework.DDQN_PAIR)}
    render(rows, tmp_path)
    with (tmp_path / "paired.csv").open() as handle:
        wide = list(csv.DictReader(handle))
    assert len(wide) == 100 and all(row["recovery_ddqn"] == "" for row in wide)
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert "response_ddqn WITH response_preganplus" in (tmp_path / "paired.sps").read_text()


def test_timeout_excludes_unresponsive_worker(service):
    service._init_default_nodes()
    task, _ = service.submit_and_schedule(InferenceTask(), SchedulingAlgorithm.DDQN_COLLECT)
    failed = task.assigned_node_id
    task.started_at = time.time() - 30
    decisions = service.recovery_coordinator.check_and_recover(service.node_tiers, service.schedulers)
    assert len(decisions) == 1 and decisions[0].action == RecoveryAction.MIGRATE
    assert task.assigned_node_id != failed


def test_split_overlap_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(framework, "TEST_MANIFEST_PATH", str(tmp_path / "test_manifest.csv"))
    for split in ("validation", "test"):
        (tmp_path / f"{split}_manifest.csv").write_text(f"sample_id,split\nleak,{split}\n")
    with pytest.raises(ValueError, match="overlap"):
        framework.ddqn_manifest("validation")
