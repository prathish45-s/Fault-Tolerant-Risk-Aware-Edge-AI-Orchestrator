"""Descriptive graph demo only. No PreGAN+ measurements or estimated effects."""
from pathlib import Path
import random

import matplotlib.pyplot as plt
import pandas as pd
import pyreadstat

out = Path(__file__).resolve().parent
source = out.parents[2] / "edge-ai-orchestrator/experiments/results/final_600/run_metrics_long.csv"
runs = pd.read_csv(source).sort_values(["scenario", "algorithm", "seed"])
metrics = ["mean_latency_ms", "sla_violation_rate_pct", "migration_count",
           "throughput_tasks_per_sec", "recovery_time_ms"]
scenarios = ["S1", "S2", "S3", "S4", "S5"]
rng = random.Random(2026)
labels = ["Proposed (measured)", "PreGAN+ (synthetic placeholder)"]
parts = []
for scenario in scenarios:
    block = runs[runs.scenario == scenario]
    original = block[block.algorithm == "PROPOSED_RISK_AWARE"]
    pool = block[block.algorithm.isin(["ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD"])]
    assert original.seed.tolist() == list(range(30)) and len(pool) == 90
    sample = pool.iloc[rng.choices(range(len(pool)), k=30)]
    for label, rows in zip(labels, [original, sample]):
        parts.append(rows[["scenario", "run_id", *metrics]].assign(series=label))
data = pd.concat(parts, ignore_index=True).rename(columns={"run_id": "source_run"})
data.to_csv(out / "synthetic_demo.csv", index=False)
sav = out / "synthetic_demo.sav"
pyreadstat.write_sav(data, str(sav), file_label="DEMO ONLY - PreGAN+ synthetic placeholder",
                     variable_measure={m: "scale" for m in metrics})
check, _ = pyreadstat.read_sav(str(sav))
pd.testing.assert_frame_equal(data, check, check_dtype=False)

fig, axes = plt.subplots(3, 2, figsize=(12, 11))
colors = ["#08766f", "#b35419"]
syntax = ["* Synthetic PreGAN+ placeholder for graph practice only.",
          "GET FILE='synthetic_demo.sav'.", "SPLIT FILE OFF."]
for i, (ax, m, title) in enumerate(zip(axes.flat, [metrics[0], *metrics], [
        "Mean latency (ms)", "Response time by scenario (ms)", "SLA violations (%)",
        "Total task migrations", "Throughput (tasks/s)", "Mean timed recovery (ms)"])):
    op = "sum" if m == "migration_count" else "mean"
    by = "scenario BY series" if i == 1 else "series"
    kind = "GROUPED" if i == 1 else "SIMPLE"
    syntax.extend(["GRAPH", f" /BAR({kind})={op.upper()}({m}) BY {by}",
                   f" /TITLE='{title} - synthetic PreGAN+ demo only'."])
    if i == 1:
        values = data.groupby(["scenario", "series"])[m].mean().unstack()[labels]
    else:
        values = data.groupby("series")[m].agg(op).loc[labels].to_frame().T
    values.plot.bar(ax=ax, color=colors, legend=False, rot=0, width=.78)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f" if i in (1, 3) else "%.3f" if i == 4 else "%.2f",
                     padding=3, fontsize=9)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel("")
    if i != 1:
        ax.set_xticks([])
    ax.margins(y=.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
syntax.append("MEANS TABLES=" + " ".join(metrics) + " BY series /CELLS=MEAN COUNT SUM.")
(out / "synthetic_demo.sps").write_text("\n".join(syntax) + "\n", encoding="ascii")
fig.suptitle("Graph practice only  |  No measured PreGAN+ results", weight="bold", fontsize=17)
fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
counts = data.groupby("series").recovery_time_ms.count().loc[labels]
fig.text(.5, .02, f"S1 Normal   S2 CPU   S3 RAM   S4 Network   S5 Node failure     |     Timed recoveries per series  {counts.iloc[0]} / {counts.iloc[1]}", ha="center")
fig.tight_layout(rect=(.02, .05, .98, .91), h_pad=3)
fig.savefig(out / "synthetic_demo.png", dpi=180)
fig.savefig(out / "synthetic_demo.pdf")
