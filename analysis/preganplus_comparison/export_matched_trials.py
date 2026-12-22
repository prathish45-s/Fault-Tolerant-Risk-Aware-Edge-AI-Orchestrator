"""Export a complete, integrity-validated live PreGAN+ and Risk-Aware Double DQN trial matrix."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "edge-ai-orchestrator"))
from experiments.ddqn_report import export, LABELS
from experiments.experiment_framework import DDQN_PAIR, DDQN_SEEDS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat


SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
ALGORITHMS = dict(zip(DDQN_PAIR, LABELS))
METRICS = {
    "mean_inference_latency_ms": ("Mean inference latency (ms)", "Lower is better"),
    "mean_latency_ms": ("Scenario-wise end-to-end response time (ms)", "Lower is better"),
    "sla_violation_rate_pct": ("SLA violation rate (%)", "Lower is better"),
    "migration_count": ("Task migration count", "Lower is better"),
    "throughput_tasks_per_sec": ("Throughput (tasks/second)", "Higher is better"),
    "recovery_time_ms": ("Fault recovery time (ms)", "Lower is better"),
}
IDENTIFIERS = ["run_id", "scenario", "seed", "algorithm"]


def load_trials(trial_dir):
    export(trial_dir)
    audit = json.loads((trial_dir / "integrity_validation.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("run_count") != 200 or audit.get("matched_blocks") != 100:
        raise ValueError("Expected a passing integrity report for 200 runs and 100 matched blocks")
    raw = pd.read_csv(trial_dir / "run_metrics_long.csv")
    trials = raw[IDENTIFIERS + list(METRICS)].copy()
    blocks = list(trials[["scenario", "seed", "algorithm"]].itertuples(index=False, name=None))
    if len(blocks) != 200 or set(blocks) != set(product(SCENARIOS, DDQN_SEEDS["ddqn200"], ALGORITHMS)):
        raise ValueError("Expected one run per scenario, seed (3000–3019), and requested algorithm")
    if trials.run_id.isna().any() or not trials.run_id.is_unique:
        raise ValueError("Expected a unique, non-missing identifier for every run")
    for metric in METRICS:
        values = pd.to_numeric(trials[metric], errors="raise")
        observed = values.dropna()
        if not np.isfinite(observed.to_numpy()).all() or (observed < 0).any():
            raise ValueError(f"Invalid observation in {metric}")
        if metric == "sla_violation_rate_pct" and (observed > 100).any():
            raise ValueError("SLA violation percentages must be between 0 and 100")
        if metric == "migration_count" and (observed % 1 != 0).any():
            raise ValueError("Migration counts must be integers")
        trials[metric] = values.astype(float)
    return trials.sort_values(["scenario", "seed", "algorithm"])


def save_charts(trials, output):
    colors = ("#276A9A", "#A75122")
    for metric, (label, direction) in METRICS.items():
        fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
        x = np.arange(len(SCENARIOS))
        for offset, (algorithm, name), color in zip((-0.16, 0.16), ALGORITHMS.items(), colors):
            ax.scatter([], [], color=color, label=name)
            selected = trials.loc[trials.algorithm == algorithm]
            for index, scenario in enumerate(SCENARIOS):
                values = selected.loc[selected.scenario == scenario, metric].dropna()
                position = index + offset
                if not values.empty:
                    jitter = np.linspace(-0.07, 0.07, len(values)) if len(values) > 1 else [0]
                    ax.scatter(position + jitter, values, color=color, alpha=0.35, s=14)
                    ax.scatter(position, values.mean(), color=color, s=50, marker="D")
                ax.text(position, 0.02, f"n={len(values)}", transform=ax.get_xaxis_transform(),
                        rotation=90, ha="center", va="bottom", fontsize=8, color=color)
        ax.set(xticks=x, xticklabels=SCENARIOS, xlim=(-0.5, len(SCENARIOS)-0.5), ylabel=label,
               title=f"{label} · {direction}\nDots show runs and diamonds show scenario means")
        ax.margins(y=0.2)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
        fig.savefig(output / f"{metric}.png", dpi=180)
        plt.close(fig)


def save_spss(trials, output):
    labels = {name: spec[0] for name, spec in METRICS.items()}
    trials.to_csv(output / "matched_trials.csv", index=False)
    pyreadstat.write_sav(trials, str(output / "matched_trials.sav"), column_labels=labels,
                        variable_value_labels={"algorithm": ALGORITHMS})
    restored, _ = pyreadstat.read_sav(str(output / "matched_trials.sav"))
    pd.testing.assert_frame_equal(trials.reset_index(drop=True), restored, check_dtype=False)
    directory = output.resolve().as_posix().replace("'", "''")
    syntax = [f"CD '{directory}'.", "GET FILE='matched_trials.sav'.", "SORT CASES BY scenario algorithm.",
              "SPLIT FILE LAYERED BY scenario algorithm.",
              f"DESCRIPTIVES VARIABLES={' '.join(METRICS)}.", "SPLIT FILE OFF."]
    for metric, (label, direction) in METRICS.items():
        title = f"{label} - {direction}"
        syntax.append(f"GRAPH /BAR(GROUPED)=MEAN({metric}) BY scenario BY algorithm\n /TITLE='{title}'.")
    (output / "matched_trials.sps").write_text("\n".join(syntax) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trials = load_trials(args.trial_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    save_spss(trials, args.output)
    save_charts(trials, args.output)


if __name__ == "__main__":
    main()
