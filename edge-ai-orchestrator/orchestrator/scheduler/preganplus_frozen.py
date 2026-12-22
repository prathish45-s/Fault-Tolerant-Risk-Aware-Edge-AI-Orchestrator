"""PreGAN+ frozen Docker transfer, adapted from imperial-qore/PreGANPlus 7bdc765.

See preganplus_assets/LICENSE and docs/DDQN_BENCHMARK.md. This is a placement
experiment, not the paper's 16-device testbed or its online training loop.
"""
from collections import deque
import hashlib
import math
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from orchestrator.scheduler.ddqn import NODES, MODELS
from orchestrator.task_manager.models import OrchestratorDecision, RecoveryAction, TaskStatus

WEIGHTS = Path(__file__).with_name("preganplus_assets") / "frozen.npz"
FROZEN_SHA256 = "8376a338aab857dc3ca882e05f1a78de3257b56654f9a19a4debf2b18c85404d"
SLOTS = 16


class FaultEncoder(nn.Module):
    """Exact star topology of Transformer_16, expressed with dense tensor operations."""

    def __init__(self):
        super().__init__()
        self.time_encoder = nn.Sequential(nn.Linear(48, 97))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(97, 1), 1,
                                             enable_nested_tensor=False)
        self.anomaly_decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(97, 1), 1)
        self.prototype_decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(97, 1), 1)
        self.anomaly_decoder2 = nn.Sequential(nn.Linear(873, 32))
        self.prototype_decoder2 = nn.Sequential(nn.Linear(873, 32))
        self.register_buffer("pe", torch.zeros(3, 1, 97))
        self.fc = nn.Linear(3, 3, bias=False)
        self.attn_fc = nn.Linear(6, 1, bias=False)

    def forward(self, window):
        # The 48 leaves have no incoming edges. Only the central node receives messages.
        source = self.fc(window.T)
        edges = torch.cat((source, torch.zeros_like(source)), dim=1)
        alpha = F.leaky_relu(self.attn_fc(edges)).softmax(dim=0)
        hub = F.elu((alpha * source).sum(dim=0, keepdim=True))
        graph = torch.cat((torch.zeros_like(source), hub)).T
        inputs = torch.cat((window, graph), dim=1) * math.sqrt(48)
        # Preserve the upstream positional encoding's broadcast across three columns.
        memory = self.encoder(inputs + self.pe)
        query = self.time_encoder(window).unsqueeze(1).expand(-1, 3, -1)
        anomaly = self.anomaly_decoder2(self.anomaly_decoder(query, memory).flatten())
        prototype = self.prototype_decoder2(self.prototype_decoder(query, memory).flatten())
        return anomaly.view(SLOTS, 2), prototype.view(SLOTS, 2)


def _load(model, data, prefix):
    state = {}
    for name in data.files:
        if name.startswith(prefix + "."):
            key = name[len(prefix) + 1:].removeprefix("gat.layer1.heads.0.").removeprefix("pos_encoder.")
            state[key] = torch.from_numpy(data[name])
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


class FrozenPreGAN:
    def __init__(self, path=WEIGHTS):
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.digest != FROZEN_SHA256:
            raise ValueError("Unverified PreGAN+ model bundle")
        with np.load(path, allow_pickle=False) as data:
            self.scale = torch.from_numpy(data["scale"])
            self.encoder = _load(FaultEncoder().double(), data, "transformer")
            self.gobi = _load(nn.Sequential(
                nn.Linear(288, 128), nn.Softplus(), nn.Linear(128, 128), nn.Softplus(),
                nn.Linear(128, 64), nn.Tanhshrink(), nn.Linear(64, 2), nn.Sigmoid()),
                data, "gobi.find")
            # In the released model LeakyReLU(True) passes 1 as negative_slope.
            self.generator = _load(nn.Sequential(
                nn.Linear(288, 64), nn.LeakyReLU(1.), nn.Linear(64, 256), nn.Tanh()
            ).double(), data, "generator.delta")
            self.discriminator = _load(nn.Sequential(
                nn.Linear(512, 64), nn.LeakyReLU(1.), nn.Linear(64, 2), nn.Softmax(dim=0)
            ).double(), data, "discriminator.probs")

    @torch.enable_grad()
    def optimize(self, cpu, demand, allocation, slot, eligible):
        # GOBI optimizes the assignment, never the weights. Only this task may move.
        fixed = torch.stack((cpu, demand), 1)
        row = allocation[slot].clone().requires_grad_(True)
        optimizer = torch.optim.AdamW([row], lr=.8)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        stable = 0
        for _ in range(200):
            before = row.detach().clone()
            plan = allocation.clone()
            plan[slot] = row
            energy, latency = self.gobi(torch.cat((fixed, plan), 1).flatten())
            optimizer.zero_grad()
            (.8 * energy + .2 * latency).backward()
            optimizer.step()
            decay.step()
            with torch.no_grad():
                if not torch.isfinite(row).all():
                    raise ValueError("Nonfinite GOBI output")
                choice = row.masked_fill(~eligible, -torch.inf).argmax()
                row.copy_(F.one_hot(choice, SLOTS))
                stable = stable + 1 if torch.equal(row, before) else 0
                if stable > 30:
                    break
        return int(row.argmax())

    @torch.no_grad()
    def correct(self, history, allocation, slot, eligible):
        scores, prototypes = self.encoder(history / self.scale)
        if not torch.isfinite(scores).all() or not torch.isfinite(prototypes).all():
            raise ValueError("Nonfinite fault encoder output")
        anomalies = scores.argmax(dim=1).bool()
        anomalies[len(NODES):] = False
        detected = anomalies.nonzero().flatten().tolist()
        original = int(allocation[slot].argmax())
        if not detected:
            return original, detected, None
        embedding = prototypes.masked_fill(~anomalies[:, None], 0.)
        schedule = allocation.double().flatten()
        candidate = schedule + 4 * self.generator(torch.cat((embedding.flatten(), schedule)))
        preference = self.discriminator(torch.cat((schedule, candidate)))
        if not torch.isfinite(preference).all():
            raise ValueError("Nonfinite discriminator output")
        if preference[0] > preference[1]:
            return original, detected, None
        # Decode the accepted generator output rather than re-reading GOBI's row.
        chosen = candidate.view(SLOTS, SLOTS)[slot].masked_fill(~eligible, -torch.inf).argmax()
        return int(chosen), detected, candidate.view(SLOTS, SLOTS)


class PreGANPlacement:
    """Transfer the released simulator policy to three live, fixed worker slots."""

    def __init__(self, manager):
        self.manager = manager
        self.model = FrozenPreGAN()
        self.lock = Lock()
        self.history = deque(maxlen=3)
        self.slots = {}
        # Load PyTorch's lazy optimizer modules before any timed requests.
        with torch.enable_grad():
            self.model.optimize(torch.zeros(SLOTS), torch.zeros(SLOTS), torch.eye(SLOTS),
                                0, torch.arange(SLOTS) < len(NODES))
        self.model.correct(torch.zeros(3, 48, dtype=torch.float64), torch.eye(SLOTS), 0,
                           torch.arange(SLOTS) < len(NODES))

    def reset(self):
        with self.lock:
            self.history.clear()
            self.slots.clear()

    def schedule(self, task, telemetries, node_tiers, model_registry):
        with self.lock:
            return self._place(task, telemetries, node_tiers, model_registry)

    def _place(self, task, nodes, tiers, registry):
        active = [t for t in self.manager.list_tasks() if t.task_id != task.task_id
                  and t.status in (TaskStatus.SCHEDULED, TaskStatus.RUNNING, TaskStatus.MIGRATING)
                  and t.assigned_node_id in NODES]
        ids = {t.task_id for t in active + [task]}
        self.slots = {k: v for k, v in self.slots.items() if k in ids}
        if len(ids) > SLOTS:
            raise ValueError("PreGAN+ supports at most 16 live task slots")
        allocation = torch.zeros(SLOTS, SLOTS)
        demand = torch.zeros(SLOTS)
        offered = torch.zeros(SLOTS, 3, dtype=torch.float64)
        eligible = torch.zeros(SLOTS, dtype=torch.bool)
        models = {}
        for j, nid in enumerate(NODES):
            node = nodes.get(nid)
            if not node or not node.is_available or nid not in tiers:
                continue
            offered[j, 0] = node.cpu_percent
            offered[j, 1] = node.ram_used_mb
            feasible = registry.find_feasible_models(
                tiers[nid], node.ram_total_mb - node.ram_used_mb, float("inf"), task.min_accuracy_pct)
            if feasible:
                eligible[j] = True
                models[j] = next((m.id for m in feasible if m.id == task.model_id), feasible[0].id)
        trace = {"policy_sha256": self.model.digest, "mask": eligible[:len(NODES)].tolist()}
        if not eligible.any():
            return OrchestratorDecision(task_id=task.task_id, action=RecoveryAction.CLOUD_FALLBACK,
                                        target_node_id="cloud-worker-1", selected_model_id=task.model_id,
                                        rationale="No feasible edge worker for PreGAN+",
                                        sla_feasibility=False, policy_trace=trace)
        max_work = max(registry.get_model(mid).gflops for mid in MODELS)
        for t in active + [task]:
            if t.task_id not in self.slots:
                self.slots[t.task_id] = min(set(range(SLOTS)) - set(self.slots.values()))
            slot = self.slots[t.task_id]
            demand[slot] = registry.get_model(t.model_id).gflops / max_work
            if t.task_id != task.task_id:
                j = NODES.index(t.assigned_node_id)
                allocation[slot, j] = 1
                # Docker carries images in memory. Use image payload size as the storage proxy.
                image = t.input_data_meta.get("image_base64") or ""
                offered[j, 2] += (len(image) * 3 // 4 - image.count("=")) / 2**20
        if not torch.isfinite(offered).all():
            raise ValueError("Nonfinite PreGAN+ input")
        self.history.append(offered.flatten())
        while len(self.history) < 3:
            self.history.appendleft(self.history[0])
        slot = self.slots[task.task_id]
        options = eligible.nonzero().flatten().tolist()
        # Repeatable initialization independent of the benchmark UUID.
        key = task.task_id.split("-PREGAN_PLUS_FROZEN-")[0] + task.task_id.split("-task-")[-1]
        start = options[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(options)]
        allocation[slot, start] = 1
        base = self.model.optimize(offered[:, 0].float()/100, demand, allocation, slot, eligible)
        allocation[slot].zero_()
        allocation[slot, base] = 1
        choice, alerts, candidate = self.model.correct(torch.stack(tuple(self.history)), allocation, slot, eligible)
        accepted = candidate is not None
        moves = []
        if accepted:
            for queued in active:
                if (queued.status != TaskStatus.SCHEDULED or queued.algorithm != task.algorithm
                        or queued.migration_count or queued.assigned_node_id not in NODES):
                    continue
                source = NODES.index(queued.assigned_node_id)
                if source not in alerts:
                    continue
                # Only move an undispatched task if the generator recommends a feasible worker.
                dest = int(candidate[self.slots[queued.task_id], :len(NODES)].argmax())
                target = nodes.get(NODES[dest])
                if dest in alerts or not target or not target.is_available or NODES[dest] not in tiers:
                    continue
                fits = registry.find_feasible_models(tiers[NODES[dest]], target.ram_total_mb - target.ram_used_mb,
                                                     float("inf"), queued.min_accuracy_pct)
                if any(m.id == queued.model_id for m in fits):
                    moves.append((queued.task_id, NODES[source], NODES[dest]))
        trace.update(gobi_index=base, index=choice, alert_slots=alerts, gan_selected=accepted,
                     suggested_moves=moves)
        return OrchestratorDecision(
            task_id=task.task_id, target_node_id=NODES[choice], selected_model_id=models[choice],
            rationale=f"PreGAN+ frozen Docker adaptation. GOBI slot {base}, alerts {alerts}, GAN selected {accepted}.",
            policy_trace=trace)
