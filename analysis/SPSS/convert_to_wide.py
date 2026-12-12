import csv
import os
import sys

long_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    "experiments", "results", "run_metrics_long.csv"
)
wide_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    "analysis", "SPSS", "edge_ai_wide_format.csv"
)

with open(long_path, "r", newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))

algorithms = [
    "ROUND_ROBIN",
    "LEAST_LOADED",
    "FIXED_THRESHOLD",
    "PROPOSED_RISK_AWARE",
]
blocks = {}
for row in rows:
    block = row["paired_block_id"]
    algorithm = row["algorithm"]
    if algorithm not in algorithms:
        raise ValueError(f"Unexpected algorithm {algorithm!r} in paired block {block!r}")
    values = blocks.setdefault(block, {})
    if algorithm in values:
        raise ValueError(
            f"Duplicate result for paired block {block!r}, algorithm {algorithm!r}"
        )
    values[algorithm] = row

for block, values in blocks.items():
    if set(values) != set(algorithms):
        raise ValueError(
            f"Incomplete paired block {block!r}: "
            f"expected {algorithms}, got {sorted(values)}"
        )
    seed_scenarios = {
        (row["seed"], row["scenario_id"]) for row in values.values()
    }
    if len(seed_scenarios) != 1:
        raise ValueError(
            f"Paired block {block!r} mixes seeds or scenarios: {seed_scenarios}"
        )

primary = [
    "mean_e2e_latency_ms",
    "completion_rate_pct",
    "sla_success_rate_pct",
    "recovery_success_rate_pct",
    "mean_recovery_time_ms",
]
fieldnames = ["paired_block_id", "seed", "scenario_id"]
for outcome in primary:
    for algorithm in algorithms:
        fieldnames.append(f"{outcome}_{algorithm}")

parent = os.path.dirname(os.path.abspath(wide_path))
os.makedirs(parent, exist_ok=True)
with open(wide_path, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    for block, values in sorted(blocks.items()):
        sample = next(iter(values.values()))
        wide = {
            "paired_block_id": block,
            "seed": sample["seed"],
            "scenario_id": sample["scenario_id"],
        }
        for outcome in primary:
            for algorithm in algorithms:
                key = f"{outcome}_{algorithm}"
                wide[key] = values.get(algorithm, {}).get(outcome, "")
        writer.writerow(wide)
