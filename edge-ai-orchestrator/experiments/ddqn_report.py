"""Generate descriptive figures and paired SPSS/PSPP data from validated evaluations."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from experiments.experiment_framework import DDQN_PAIR, DDQN_SEEDS, SCENARIOS, validate_dataset

METRICS = [
    ("mean_inference_latency_ms", "inference", "Mean inference latency (ms)"),
    ("mean_latency_ms", "response", "End-to-end response time (ms)"),
    ("sla_violation_rate_pct", "sla", "SLA violations (%)"),
    ("migration_count", "migrations", "Recorded migration actions per run"),
    ("throughput_tasks_per_sec", "throughput", "Throughput (tasks/s)"),
    ("recovery_time_ms", "recovery", "Successful fault recovery time (ms)"),
]
GUARDRAILS = [
    ("completion_rate_pct", "completion", "Task completion (%)"),
    ("mean_accuracy_pct", "accuracy", "Classification accuracy (%)"),
    ("recovery_attempt_count", "attempts", "Recovery attempts"),
    ("recovery_success_rate_pct", "success", "Recovery success (%)"),
]
LABELS = ("Risk-aware rules", "Risk-aware Double DQN")


def render(rows, dest):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    dest.mkdir(exist_ok=True)
    fields = ["scenario", "seed"] + [m + suffix for _, m, _ in METRICS + GUARDRAILS for suffix in ("_rules", "_ddqn")]
    wide = []
    for scenario in SCENARIOS:
        for seed in DDQN_SEEDS["ddqn200"]:
            pair = [rows[scenario, seed, alg] for alg in DDQN_PAIR]
            values = [float(r[col]) if r[col] != "" else None for col, _, _ in METRICS + GUARDRAILS for r in pair]
            if any(v is not None and not math.isfinite(v) for v in values):
                raise ValueError("Invalid numeric metric")
            wide.append([int(scenario[1:]), seed, *values])
    with (dest / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(wide)
    syntax = ["DATA LIST FREE /", *["  " + " ".join(fields[i:i+6]) for i in range(0, len(fields), 6)]]
    syntax[-1] += "."
    syntax.append("BEGIN DATA")
    syntax += [" ".join("." if v is None else str(v) for v in r) for r in wide]
    syntax += ["END DATA.", "SORT CASES BY scenario.", "SPLIT FILE BY scenario.",
               "DESCRIPTIVES VARIABLES=" + " ".join(fields[2:14]) + ".",
               "DESCRIPTIVES VARIABLES=" + " ".join(fields[14:]) + ".",
               "T-TEST PAIRS=response_ddqn WITH response_rules (PAIRED) /CRITERIA=CI(.95).",
               "SPLIT FILE OFF."]
    # Use complete five-scenario sets to weight each seed equally in the primary comparison.
    primary = []
    for seed in DDQN_SEEDS["ddqn200"]:
        pairs = [r[4:6] for r in wide if r[1] == seed]
        if all(value is not None for pair in pairs for value in pair):
            primary.append([seed, *[statistics.fmean(column) for column in zip(*pairs)]])
    with (dest / "seed_response.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "rules_ms", "ddqn_ms", "ddqn_minus_rules_ms"])
        writer.writerows([s, rules, ddqn, ddqn-rules] for s, rules, ddqn in primary)
    if len(primary) >= 2:
        syntax += ["NEW FILE.", "DATA LIST FREE / seed rules_ms ddqn_ms.", "BEGIN DATA"]
        syntax += [" ".join(map(str, r)) for r in primary]
        syntax += ["END DATA.", "T-TEST PAIRS=ddqn_ms WITH rules_ms (PAIRED) /CRITERIA=CI(.95)."]
    (dest / "paired.sps").write_text("\n".join(syntax) + "\n", encoding="utf8")
    for number, (_, metric, title) in enumerate(METRICS, 1):
        fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
        ax.set_title(title, loc="left", weight="bold", fontsize=16, pad=32)
        direction = "Higher" if metric == "throughput" else "Lower"
        ax.text(0, 1.025, f"{direction} is better  |  Mean of available runs, n shown per bar",
                transform=ax.transAxes, color="#40566b")
        for j, color in enumerate(("#40618a", "#008070")):
            heights, labels = [], []
            for scenario in range(1, 6):
                values = [r[number*2+j] for r in wide if r[0] == scenario and r[number*2+j] is not None]
                mean = statistics.fmean(values) if values else 0
                heights.append(mean)
                labels.append(f"{mean:.2f}\nn={len(values)}" if values else "N/A")
            bars = ax.bar([i + (j-.5)*.4 for i in range(5)], heights, .36, color=color, label=LABELS[j])
            ax.bar_label(bars, labels, fontsize=9, padding=4)
        ax.set_xticks(range(5), ["S1 Normal", "S2 CPU", "S3 Memory", "S4 Network", "S5 Failure"])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2, frameon=False)
        fig.savefig(dest / f"{number}_{metric}.png", dpi=180)
        plt.close(fig)


def export(folder):
    meta = json.loads((folder / "experiment_metadata.json").read_text())
    if meta["dataset_split"] != "test" or not meta["policy_sha256"]:
        raise ValueError("Missing test split or policy identity")
    validate_dataset(str(folder), DDQN_SEEDS["ddqn200"], 12, DDQN_PAIR)
    with (folder / "run_metrics_long.csv").open(newline="") as f:
        rows = {(r["scenario"], int(r["seed"]), r["algorithm"]): r for r in csv.DictReader(f)}
    render(rows, folder / "comparison")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
