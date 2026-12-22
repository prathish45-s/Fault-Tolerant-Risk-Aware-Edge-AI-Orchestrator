"""No test fixtures are written to a research results directory."""

import pytest
import torch

from experiments.ddqn_report import export, render
from experiments.experiment_framework import DDQN_PAIR, DDQN_SEEDS, SPECIAL_MODES, policy_identities
from orchestrator.api.app import OrchestratorService
from orchestrator.scheduler.ddqn import SCHEMA, network
from orchestrator.scheduler.preganplus_frozen import FROZEN_SHA256, FrozenPreGAN, NODES
from orchestrator.task_manager.models import (
    EdgeNodeTelemetry, InferenceTask, OrchestratorDecision, RecoveryAction, SchedulingAlgorithm, TaskStatus,
)


def test_only_paper_pair(tmp_path):
    assert DDQN_PAIR == ("PREGAN_PLUS_FROZEN", "RISK_AWARE_DDQN")
    assert SPECIAL_MODES["preganplus200"] == SPECIAL_MODES["ddqn200"] == DDQN_PAIR
    assert len(DDQN_SEEDS["ddqn200"]) == 20
    with pytest.raises(ValueError, match="matched"):
        render({("S1", 3000, "PROPOSED_RISK_AWARE"): {}}, tmp_path)
    (tmp_path / "experiment_metadata.json").write_text('{"dataset_split":"test","policy_sha256":"old"}')
    with pytest.raises(ValueError, match="Historical"):
        export(tmp_path)


def test_dispatch_evidence_enforced():
    records = [
        {"run_row": {"algorithm": alg}, "task_rows": [{"task_id": alg}],
         "placements": [{"task_id": alg, "policy_trace": {"policy_sha256": digest}}]}
        for alg, digest in zip(DDQN_PAIR, [FROZEN_SHA256, "a"*64])]
    assert policy_identities(records, DDQN_PAIR, 1)[DDQN_PAIR[0]] == FROZEN_SHA256
    records[0]["placements"][0]["policy_trace"]["policy_sha256"] = "substitution"
    with pytest.raises(ValueError):
        policy_identities(records, DDQN_PAIR, 1)


def test_unknown_baseline_file_fails_closed(tmp_path):
    path = tmp_path / "bad.npz"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unverified"):
        FrozenPreGAN(path)


@pytest.fixture(scope="module")
def paired_service(tmp_path_factory):
    path = tmp_path_factory.mktemp("transfer")
    fixture = path / "ddqn.pt"
    torch.save({"schema": SCHEMA, "split": "validation", "updates": 1,
                "weights": network().state_dict()}, fixture)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("EDGE_PREGANPLUS", "1")
        env.setenv("EDGE_DDQN_POLICY", str(fixture))
        service = OrchestratorService(db_path=str(path / "test.db"))
        yield service


def test_dispatches_both_models_and_resets_history(paired_service):
    service = paired_service
    service._init_default_nodes()
    assert service.preganplus_sha256 == FROZEN_SHA256 != service.policy_sha256
    for name, digest in zip(DDQN_PAIR, [FROZEN_SHA256, service.policy_sha256]):
        task, decision = service.submit_and_schedule(InferenceTask(), SchedulingAlgorithm(name))
        assert task.algorithm.value == name and task.assigned_node_id in NODES
        assert decision.policy_trace["policy_sha256"] == digest
    pregan = service.schedulers[SchedulingAlgorithm.PREGAN_PLUS_FROZEN]
    assert len(pregan.history) == 3
    service.reset_runtime_state(reset_db=False)
    assert not pregan.history and not pregan.slots


def test_prevent_invalid_placement(paired_service):
    service = paired_service
    scheduler = service.schedulers[SchedulingAlgorithm.PREGAN_PLUS_FROZEN]
    nodes = {n: EdgeNodeTelemetry(n, is_available=False) for n in NODES}
    task = InferenceTask(min_accuracy_pct=90.)
    assert scheduler.schedule(task, nodes, service.node_tiers, service.model_registry).action == RecoveryAction.CLOUD_FALLBACK
    nodes[NODES[2]].is_available = True
    decision = scheduler.schedule(task, nodes, service.node_tiers, service.model_registry)
    assert decision.target_node_id == NODES[2] and decision.selected_model_id == "resnet18"
    assert decision.policy_trace["mask"] == [False, False, True]


def test_real_generator_discriminator_on_alert(paired_service, monkeypatch):
    model = paired_service.schedulers[SchedulingAlgorithm.PREGAN_PLUS_FROZEN].model
    scores = torch.tensor([[0., 1.]] + [[1., 0.]]*15, dtype=torch.double)
    monkeypatch.setattr(model.encoder, "forward", lambda x: (scores, torch.zeros(16, 2, dtype=torch.double)))
    calls = []
    hook = model.discriminator.register_forward_hook(lambda m, x, y: calls.append(y.shape))
    try:
        i, alerts, _ = model.correct(torch.zeros(3, 48), torch.eye(16), 0, torch.arange(16) < 3)
        assert alerts == [0] and i < 3 and calls == [(2,)]
    finally:
        hook.remove()


def test_preemptive_moves_skip_running_and_unrelated_tasks(paired_service):
    service = paired_service
    tasks = [InferenceTask(algorithm=SchedulingAlgorithm.PREGAN_PLUS_FROZEN) for _ in range(3)]
    for t in tasks:
        service.task_manager.submit_task(t)
        t.assigned_node_id = NODES[0]
        t.status = TaskStatus.SCHEDULED
    tasks[1].status = TaskStatus.RUNNING
    tasks[2].algorithm = SchedulingAlgorithm.RISK_AWARE_DDQN
    d = OrchestratorDecision(policy_trace={"suggested_moves": [(t.task_id, NODES[0], NODES[1]) for t in tasks]})
    service._apply_pregan_moves(d)
    assert d.policy_trace["queued_moves"] == 1
    assert [t.assigned_node_id for t in tasks] == [NODES[1], NODES[0], NODES[0]]
