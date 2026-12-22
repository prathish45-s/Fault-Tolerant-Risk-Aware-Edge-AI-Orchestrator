"""Offline Double DQN from ordered, measured validation dispatches only."""
import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.experiment_framework import COLLECTION, DDQN_SEEDS, SCENARIOS, ddqn_manifest
from orchestrator.scheduler.ddqn import ACTIONS, SCHEMA, WIDTH, network


def reward(attempts):
    # Count one logical outcome even if the task was replicated or retried.
    if all(a["completion_status"] == "FAILED" for a in attempts):
        return -2.
    accepted = [a for a in attempts if a["result_accepted"] is True]
    if len(accepted) != 1 or accepted[0]["inference_source"] != "actual_neural_network":
        raise ValueError("Missing or ambiguous measured inference")
    row = accepted[0]
    if row["accuracy_result"] not in (0., 100.) or row["completion_status"] != "COMPLETED":
        raise ValueError("Missing classification outcome")
    ratio = row["end_to_end_latency_ms"] / row["deadline_ms"]
    if not 0 <= ratio < float("inf"):
        raise ValueError("Invalid response time")
    return (1. + .5 * row["accuracy_result"] / 100 - .5 * min(ratio, 2.)
            - float(ratio > 1) - .25 * float(row["recovery_attempt"]))


def episode(record, allowed_samples):
    if record["run_row"]["algorithm"] != COLLECTION[0]:
        raise ValueError("Only exploration records can be used for training")
    attempts = defaultdict(list)
    for a in record["task_rows"]:
        if a["sample_id"] not in allowed_samples or a["algorithm"] != COLLECTION[0]:
            raise ValueError("Unexpected sample or policy in training ledger")
        attempts[a["task_id"]].append(a)
    placements = record["placements"]
    if len(attempts) != len(placements) or set(attempts) != {p["task_id"] for p in placements}:
        raise ValueError("Incomplete placement sequence")
    transitions = []
    for i, p in enumerate(placements):
        trace = p["policy_trace"]
        action = trace["index"]
        mask = trace["mask"]
        if (trace["policy_sha256"] is not None or len(mask) != len(ACTIONS)
                or len(trace["state"]) != WIDTH or not all(type(x) is bool for x in mask)):
            raise ValueError("Invalid exploration trace")
        if action is None and not any(mask) and p["action"] == "CLOUD_FALLBACK":
            continue
        if (type(action) is not int or not 0 <= action < len(ACTIONS) or not mask[action]
                or ACTIONS[action] != (p["target_node_id"], p["selected_model_id"])):
            raise ValueError("Invalid exploration action")
        following = placements[i+1]["policy_trace"] if i+1 < len(placements) else None
        # A forced cloud action ends the preceding segment. Never cross run boundaries.
        transitions.append((trace["state"], action, reward(attempts[p["task_id"]]),
                            following["state"] if following else [0.] * WIDTH,
                            following["mask"] if following else [False] * len(ACTIONS)))
    return transitions


@torch.no_grad()
def double_targets(online, target, rewards, next_states, masks, gamma):
    # Online selects the eligible action. The independent target network evaluates it.
    best = online(next_states).masked_fill(~masks, -torch.inf).argmax(1, keepdim=True)
    values = target(next_states).gather(1, best).squeeze(1)
    return rewards + gamma * values.masked_fill(~masks.any(1), 0.)


def fit(transitions, seed=42, updates=500):
    if len(transitions) < 32 or updates <= 0:
        raise ValueError("At least one full minibatch and one update required")
    torch.manual_seed(seed)
    online = network()
    target = copy.deepcopy(online).requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=.001)
    states, actions, rewards, following, masks = map(torch.tensor, zip(*transitions))
    if not all(torch.isfinite(t).all() for t in (states, rewards, following)):
        raise ValueError("Nonfinite replay data")
    for step in range(1, updates + 1):
        batch = torch.randint(len(actions), (32,))
        y = double_targets(online, target, rewards[batch], following[batch], masks[batch], .9)
        q = online(states[batch]).gather(1, actions[batch, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0:
            target.load_state_dict(online.state_dict())
    return dict(weights=online.state_dict(), schema=SCHEMA, updates=updates, seed=seed,
                split="validation", transitions=len(actions), action_counts=dict(Counter(actions.tolist())))


def train(folder, output):
    report = json.loads((folder / "integrity_validation.json").read_text())
    meta = json.loads((folder / "experiment_metadata.json").read_text())
    if report["status"] != "PASS" or meta["dataset_split"] != "validation":
        raise ValueError("Require validated collection data")
    samples = {s["sample_id"] for s in ddqn_manifest("validation")}
    raw = (folder / "checkpoints/completed_runs.jsonl").read_bytes()
    expected = {(s, seed) for s in SCENARIOS for seed in DDQN_SEEDS["ddqn_train"]}
    replay = []
    for line in raw.splitlines():
        record = json.loads(line)
        row = record["run_row"]
        block = (row["scenario"], row["seed"])
        if block not in expected or len(record["placements"]) != 12:
            raise ValueError("Unexpected or duplicate training block")
        expected.remove(block)
        replay.extend(episode(record, samples))
    if expected or len({a for _, a, *_ in replay}) != len(ACTIONS):
        raise ValueError("Insufficient training coverage across scenarios or placement actions")
    torch.set_num_threads(1)
    checkpoint = fit(replay)
    checkpoint["ledger_sha256"] = hashlib.sha256(raw).hexdigest()
    checkpoint["manifest_sha256"] = meta["manifest_sha256"]
    with output.open("xb") as handle:
        torch.save(checkpoint, handle)
    print("Saved frozen policy", output, "action counts", checkpoint["action_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.folder, args.output)
