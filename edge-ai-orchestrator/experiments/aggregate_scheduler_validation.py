"""Aggregate and validate isolated restored-state scheduler blocks."""

import argparse
import csv
import json
import math
import os
import statistics
from datetime import datetime, timezone


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(ROOT, "experiments", "results", "research_validation", "scheduler_restored_state")
FILES = ("run_metrics_long.csv", "task_events.csv", "recovery_events.csv")
EXPECTED_ALGORITHMS = {
    "ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD", "PROPOSED_RISK_AWARE"
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_header(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return csv.DictReader(handle).fieldnames


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def summarize(values):
    values = [float(value) for value in values if value not in (None, "")]
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower, upper = math.floor(position), math.ceil(position)
    p95 = ordered[lower] if lower == upper else (
        ordered[lower] * (upper - position) + ordered[upper] * (position - lower)
    )
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": p95,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2031, 2032, 2033, 2034, 2035])
    args = parser.parse_args()
    aggregated = {name: [] for name in FILES}
    blocks = []
    for seed in args.seeds:
        seed_dir = os.path.join(args.root, f"seed-{seed}")
        seed_runs = read_csv(os.path.join(seed_dir, FILES[0]))
        seed_tasks = read_csv(os.path.join(seed_dir, FILES[1]))
        seed_recoveries = read_csv(os.path.join(seed_dir, FILES[2]))
        if len(seed_runs) != 4 or {row["algorithm"] for row in seed_runs} != EXPECTED_ALGORITHMS:
            raise AssertionError(f"Seed {seed} is not a complete four-algorithm block")
        if any(row["initial_state_reset"].lower() != "true" for row in seed_runs):
            raise AssertionError(f"Seed {seed} contains a run without restored initial state")
        if any(int(row["seed"]) != seed or row["scenario_id"] != "S1" for row in seed_runs):
            raise AssertionError(f"Seed {seed} mixes a different seed or scenario")
        if len(seed_tasks) != 4 or any(row["attempt_status"] != "COMPLETED" for row in seed_tasks):
            raise AssertionError(f"Seed {seed} does not contain four completed actual tasks")
        if len({row["run_id"] for row in seed_runs}) != 4:
            raise AssertionError(f"Seed {seed} contains duplicate run IDs")
        blocks.append({
            "paired_block_id": seed_runs[0]["paired_block_id"],
            "seed": seed,
            "scenario_id": "S1",
            "algorithm_order": [row["algorithm"] for row in sorted(seed_runs, key=lambda row: int(row["run_order"]))],
            "run_ids": [row["run_id"] for row in sorted(seed_runs, key=lambda row: int(row["run_order"]))],
            "all_initial_states_reset": True,
            "all_actual_inferences_accepted": all(row["result_accepted"].lower() == "true" for row in seed_tasks),
        })
        aggregated[FILES[0]].extend(seed_runs)
        aggregated[FILES[1]].extend(seed_tasks)
        aggregated[FILES[2]].extend(seed_recoveries)

    for name, rows in aggregated.items():
        header_path = os.path.join(args.root, "seed-" + str(args.seeds[0]), name)
        write_csv(os.path.join(args.root, name), rows, read_header(header_path))
    if len({row["run_id"] for row in aggregated[FILES[0]]}) != len(aggregated[FILES[0]]):
        raise AssertionError("Aggregate contains duplicate run IDs")
    if len({row["task_id"] for row in aggregated[FILES[1]]}) != len(aggregated[FILES[1]]):
        raise AssertionError("Aggregate contains duplicate task IDs")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "seed_count": len(blocks),
        "paired_blocks": blocks,
        "run_count": len(aggregated[FILES[0]]),
        "task_count": len(aggregated[FILES[1]]),
        "recovery_event_count": len(aggregated[FILES[2]]),
        "null_metric_cells": {
            name: {
                column: sum(1 for row in rows if row.get(column, "") == "")
                for column in ("mean_recovery_time_ms", "recovery_success_rate_pct")
                if rows and column in rows[0]
            }
            for name, rows in aggregated.items()
        },
        "metrics_by_algorithm": {
            algorithm: {
                metric: summarize(
                    row.get(metric) for row in aggregated[FILES[0]]
                    if row.get("algorithm") == algorithm
                )
                for metric in (
                    "mean_e2e_latency_ms", "median_e2e_latency_ms",
                    "p95_e2e_latency_ms", "completion_rate_pct",
                    "sla_success_rate_pct", "throughput_tasks_per_s",
                    "mean_recovery_time_ms", "recovery_success_rate_pct",
                )
            }
            for algorithm in sorted(EXPECTED_ALGORITHMS)
        },
        "interpretation": "Five matched normal-operation blocks; descriptive comparison only, no inferential significance test.",
    }
    output = os.path.join(args.root, "paired_blocks_summary.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({
        "status": report["status"], "run_count": report["run_count"],
        "task_count": report["task_count"], "seed_count": report["seed_count"],
        "summary": output,
    }, indent=2))


if __name__ == "__main__":
    main()
