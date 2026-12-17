"""Descriptive graph demo only. No PreGAN+ measurements or estimated effects."""

from pathlib import Path
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED


import random

import matplotlib.pyplot as plt
import pandas as pd
import pyreadstat


def save_viewer(folder, figures):
    if len(figures) != 6:
        raise ValueError("Expected six charts")
    with ZipFile(folder / "six_graphs.spv", "w", ZIP_DEFLATED) as archive:
        for number, (title, png) in enumerate(figures, 1):
            name = f"{number:010}_Imagegeneric.png"
            root = ET.Element(
                "heading",
                {
                    "xmlns": "http://xml.spss.com/spss/viewer/viewer-tree",
                    "creator": "Edge AI graph demo",
                    "creator-version": "21",
                },
            )
            ET.SubElement(root, "label").text = "Synthetic PreGAN+ demo"
            item = ET.SubElement(root, "container", visibility="visible")
            ET.SubElement(item, "label").text = f"{number}. {title}"
            ET.SubElement(item, "object", type="unknown", uri=name)
            archive.writestr(name, png)
            archive.writestr(
                f"outputViewer{number - 1:010}_heading.xml",
                ET.tostring(root, encoding="UTF-8", xml_declaration=True),
            )
        archive.writestr("META-INF/MANIFEST.MF", "allowPivoting=true")


out = Path(__file__).resolve().parent
source = (
    out.parents[2]
    / "edge-ai-orchestrator/experiments/results/final_600/run_metrics_long.csv"
)
runs = pd.read_csv(source).sort_values(["scenario", "algorithm", "seed"])
metrics = [
    "mean_latency_ms",
    "sla_violation_rate_pct",
    "migration_count",
    "throughput_tasks_per_sec",
    "recovery_time_ms",
]
scenarios = ["S1", "S2", "S3", "S4", "S5"]
rng = random.Random(2026)
labels = ["Proposed (measured)", "PreGAN+ (synthetic placeholder)"]
parts = []
for scenario in scenarios:
    block = runs[runs.scenario == scenario]
    original = block[block.algorithm == "PROPOSED_RISK_AWARE"]
    pool = block[
        block.algorithm.isin(["ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD"])
    ]
    assert original.seed.tolist() == list(range(30)) and len(pool) == 90
    sample = pool.iloc[rng.choices(range(len(pool)), k=30)]
    for label, rows in zip(labels, [original, sample]):
        parts.append(rows[["scenario", "run_id", *metrics]].assign(series=label))
data = pd.concat(parts, ignore_index=True).rename(columns={"run_id": "source_run"})
data.to_csv(out / "synthetic_demo.csv", index=False)
sav = out / "synthetic_demo.sav"
pyreadstat.write_sav(
    data,
    str(sav),
    file_label="DEMO ONLY - PreGAN+ synthetic placeholder",
    variable_measure={m: "scale" for m in metrics},
)
check, _ = pyreadstat.read_sav(str(sav))
pd.testing.assert_frame_equal(data, check, check_dtype=False)
labels.reverse()
colors = ["#b95616", "#006e75"]
names = [
    "Normal operation",
    "CPU overload",
    "Memory pressure",
    "Network degradation",
    "Node failure",
]
latency = "mean_latency_ms"
charts = [
    (
        "Mean latency",
        latency,
        " ms",
        2,
        "Average time per task across all five scenarios. Lower is faster.",
    ),
    (
        "Response time by scenario",
        latency,
        " ms",
        2,
        "Each pair shows the average time per task in one condition.",
    ),
    (
        "SLA violation rate",
        "sla_violation_rate_pct",
        "%",
        2,
        "Share of tasks that missed their deadline. Lower is better.",
    ),
    (
        "Task migration count",
        "migration_count",
        "",
        0,
        "Total task moves across 150 runs per series.",
    ),
    (
        "Throughput",
        "throughput_tasks_per_sec",
        " tasks/s",
        3,
        "Average tasks processed per second. Higher is faster.",
    ),
    (
        "Fault recovery time",
        "recovery_time_ms",
        " ms",
        2,
        "Average after node failure. Only runs with recorded recovery times count.",
    ),
]
figures = []
for i, (title, col, unit, places, caption) in enumerate(charts, 1):
    grouped = i == 2
    fig, ax = plt.subplots(figsize=(10, 7 if grouped else 4))
    fig.subplots_adjust(
        left=0.245,
        right=0.975,
        top=0.76 if grouped else 0.65,
        bottom=0.13 if grouped else 0.18,
    )
    fig.text(
        0.035, 0.91, f"{i:02}   {title}", fontsize=20, weight="bold", color="#132d44"
    )
    fig.text(0.035, 0.83 if grouped else 0.80, caption, fontsize=12, color="#40556a")
    groups = list(data.groupby("scenario")) if grouped else [("all", data)]
    bars = []
    for k, (_, block) in enumerate(groups):
        for j, label in enumerate(labels):
            values = block.loc[block.series == label, col].dropna()
            value = values.sum() if i == 4 else values.mean()
            name = ["PreGAN+ (synthetic)", "Proposed (measured)"][j]
            if i == 6:
                name += f"\n{len(values)} timed runs"
            bars.append((k * 3 + j, name, value, j))
    for y, name, value, j in bars:
        ax.barh(y, value, height=0.72, color=colors[j])
        ax.annotate(
            f"{value:,.{places}f}{unit}",
            (value, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=12,
            weight="bold",
        )
    ax.set_xlim(0, max(b[2] for b in bars) * 1.32)
    ax.invert_yaxis()
    ax.axis("off")
    if grouped:
        for k, name in enumerate(names):
            ax.text(
                -0.025,
                k * 3 + 0.5,
                name,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=12,
            )
        ax.legend(
            ax.containers[:2],
            [b[1] for b in bars[:2]],
            loc="lower left",
            bbox_to_anchor=(0, 0.99),
            ncol=2,
            frameon=False,
            fontsize=11,
        )
    else:
        for y, name, _, j in bars:
            ax.text(
                -0.025,
                y,
                name,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=12,
                color=colors[j],
            )
    fig.text(
        0.035,
        0.045,
        "DEMO ONLY     PreGAN+ uses random samples from other schedulers. No PreGAN+ benchmark was run.",
        fontsize=10,
        color="#83451d",
    )
    preview = BytesIO()
    fig.savefig(preview, format="png", dpi=90)
    figures.append((title, preview.getvalue()))
    plt.close(fig)
save_viewer(out, figures)
