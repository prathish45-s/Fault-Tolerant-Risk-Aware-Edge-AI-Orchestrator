"""Deterministic burst simulation. Run from the backend with python -m experiments.placement_replay."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from orchestrator.decision_engine.multi_action import MultiActionDecisionEngine
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.risk_engine.risk_scorer import RiskEngine
from orchestrator.task_manager.models import EdgeNodeTelemetry, InferenceTask

TIERS = {"edge-node-1": "low", "edge-node-2": "medium", "edge-node-3": "high"}


def simulate(scenario, tasks, engine):
    # All twelve requests arrive together. One serial worker per node.
    nodes = {
        nid: EdgeNodeTelemetry(
            node_id=nid,
            cpu_percent=20,
            ram_percent=25,
            ram_total_mb=ram,
            ram_used_mb=ram / 4,
            network_latency_ms=20,
        )
        for nid, ram in zip(TIERS, (2048, 4096, 8192))
    }
    low = nodes["edge-node-1"]
    if scenario == "S2":
        low.cpu_percent = 90
    elif scenario == "S3":
        low.ram_percent = 90
        low.ram_used_mb = 0.9 * low.ram_total_mb
    elif scenario == "S4":
        low.network_latency_ms = 370
    elif scenario == "S5":
        nodes["edge-node-3"].is_available = False
    busy = defaultdict(float)
    latency = []
    missed = below_floor = lightweight = 0
    for row in sorted(tasks, key=lambda r: r["task_id"]):
        task = InferenceTask(
            task_id=row["task_id"],
            deadline_ms=float(row["deadline_ms"]),
            min_accuracy_pct=float(row["min_accuracy_pct"]),
            model_id=row["requested_model"],
        )
        decision = engine.decide(task, nodes, node_tiers=TIERS)
        nid = decision.target_node_id
        node = nodes[nid]
        model = engine.model_registry.get_model(decision.selected_model_id)
        assert (
            node.is_available
            and model.min_ram_mb <= node.ram_total_mb - node.ram_used_mb
        )
        busy[nid] += model.expected_latency_ms[TIERS[nid]]
        node.queue_length += 1
        latency.append(busy[nid] + node.network_latency_ms)
        missed += latency[-1] > task.deadline_ms
        below_floor += model.top1_accuracy_pct < task.min_accuracy_pct
        lightweight += model.id == "mobilenet_v3_small"
    return round(mean(latency), 4), missed, below_floor, lightweight


def main():
    blocks = defaultdict(list)
    path = Path(__file__).parent / "results/final_600/task_events.csv"
    with path.open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if (
                row["algorithm"] == "PROPOSED_RISK_AWARE"
                and row["result_accepted"] == "True"
            ):
                blocks[row["scenario"], int(row["seed"])].append(row)
    assert set(blocks) == {(f"S{i}", seed) for i in range(1, 6) for seed in range(30)}
    engine = MultiActionDecisionEngine(ModelRegistry(), RiskEngine())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "scenario",
            "seed",
            "simulated_mean_ms",
            "simulated_misses",
            "profile_below_floor",
            "mobilenet_count",
        ]
    )
    for key, tasks in sorted(blocks.items()):
        assert len(tasks) == len({r["task_id"] for r in tasks}) == 12
        writer.writerow([*key, *simulate(key[0], tasks, engine)])


if __name__ == "__main__":
    main()
