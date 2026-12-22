"""Constrained edge placement. Only exploration and frozen inference run in the API."""
import hashlib
import io
import math
import time
from pathlib import Path

import torch
from torch import nn

from orchestrator.task_manager.models import OrchestratorDecision, RecoveryAction, RiskCategory

NODES = ("edge-node-1", "edge-node-2", "edge-node-3")
MODELS = ("mobilenet_v3_small", "resnet18")
ACTIONS = tuple((node, model) for node in NODES for model in MODELS)
FEATURES = ("cpu", "ram", "network", "depth", "risk", "finish", "remaining",
            "accuracy_margin", "requested", "eligible")
WIDTH = len(ACTIONS) * len(FEATURES)
SCHEMA = {"version": 1, "actions": ACTIONS, "features": FEATURES}


def network():
    return nn.Sequential(nn.Linear(WIDTH, 64), nn.ReLU(), nn.Linear(64, 32),
                         nn.ReLU(), nn.Linear(32, len(ACTIONS)))


class DoubleDQNScheduler:
    def __init__(self, engine, checkpoint=None):
        self.engine = engine
        self.policy = None
        self.digest = None
        if checkpoint is not None:
            raw = Path(checkpoint).read_bytes()
            data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if data["schema"] != SCHEMA or data["updates"] <= 0 or data["split"] != "validation":
                raise ValueError("Incompatible or untrained DDQN checkpoint")
            self.policy = network()
            self.policy.load_state_dict(data["weights"])
            if not all(torch.isfinite(p).all() for p in self.policy.parameters()):
                raise ValueError("Nonfinite policy weights")
            self.policy.eval().requires_grad_(False)
            self.digest = hashlib.sha256(raw).hexdigest()

    def observe(self, task, nodes, tiers, registry):
        remaining = max(0., task.deadline_ms - 1000 * (time.time() - task.created_at))
        features, eligible, timely = [], [], []
        for nid in NODES:
            node, tier = nodes.get(nid), tiers.get(nid)
            if not node or not node.is_available or not tier:
                features.extend([[0.] * (len(FEATURES) - 1)] * len(MODELS))
                eligible.extend([False] * len(MODELS))
                timely.extend([False] * len(MODELS))
                continue
            risk = self.engine.risk_engine.evaluate_node(node)
            free = node.ram_total_mb - node.ram_used_mb
            candidates = {m.id: m for m in registry.find_feasible_models(
                tier, free, float("inf"), task.min_accuracy_pct)}
            delay = node.network_latency_ms + self.engine._queue_delay_ms(node, tier)
            for mid in MODELS:
                model = candidates.get(mid)
                ok = (model is not None and tier in model.expected_latency_ms
                      and risk.category != RiskCategory.CRITICAL)
                finish = delay + model.expected_latency_ms[tier] if ok else 0.
                eligible.append(ok)
                timely.append(ok and finish <= remaining)
                features.append([node.cpu_percent / 100, node.ram_percent / 100,
                                 node.network_latency_ms / 1000,
                                 max(node.queue_length, node.active_tasks) / 12,
                                 risk.risk_score, finish / 1000, remaining / 1000,
                                 (model.top1_accuracy_pct - task.min_accuracy_pct) / 100 if ok else 0.,
                                 float(mid == task.model_id)])
        mask = timely if any(timely) else eligible
        state = [x for row, flag in zip(features, mask) for x in (*row, float(flag))]
        if not all(map(math.isfinite, state)):
            raise ValueError("Invalid DDQN observation")
        return state, mask, any(timely)

    @torch.inference_mode()
    def schedule(self, task, telemetries, node_tiers, model_registry):
        state, mask, timely = self.observe(task, telemetries, node_tiers, model_registry)
        options = [i for i, flag in enumerate(mask) if flag]
        trace = dict(state=state, mask=mask, index=None, policy_sha256=self.digest)
        if not options:
            return OrchestratorDecision(
                task_id=task.task_id, action=RecoveryAction.CLOUD_FALLBACK,
                target_node_id="cloud-worker-1", selected_model_id=task.model_id,
                rationale="No eligible edge placement. Best-effort cloud fallback.",
                sla_feasibility=False, policy_trace=trace)
        if self.policy is None:
            # The experiment's UUID varies across invocations. Seed by block and task position.
            key = task.task_id.split("-DDQN_COLLECT-")[0] + task.task_id.split("-task-")[-1]
            idx = options[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(options)]
            reason = "Validation exploration"
        else:
            q = self.policy(torch.tensor(state, dtype=torch.float32))
            if not torch.isfinite(q).all():
                raise ValueError("Invalid DDQN prediction")
            idx = q.masked_fill(~torch.tensor(mask), -torch.inf).argmax().item()
            reason = f"Frozen Double DQN, Q={q[idx].item():.4f}"
        nid, mid = ACTIONS[idx]
        trace["index"] = idx
        return OrchestratorDecision(
            task_id=task.task_id, target_node_id=nid, selected_model_id=mid,
            risk_score_at_decision=state[idx * len(FEATURES) + FEATURES.index("risk")],
            rationale=f"{reason} selected {nid} / {mid} from {len(options)} feasible pairs.",
            sla_feasibility=timely, policy_trace=trace)
