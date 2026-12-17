"""Build six measured charts. Paper annotations are separate literature references."""

import argparse
import shutil
from pathlib import Path
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED


import matplotlib

matplotlib.use("Agg")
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
                    "creator": "Edge AI results",
                    "creator-version": "21",
                },
            )
            ET.SubElement(root, "label").text = "Measured scheduler comparison"
            item = ET.SubElement(root, "container", visibility="visible")
            ET.SubElement(item, "label").text = f"{number}. {title}"
            ET.SubElement(item, "object", type="unknown", uri=name)
            archive.writestr(name, png)
            archive.writestr(
                f"outputViewer{number - 1:010}_heading.xml",
                ET.tostring(root, encoding="UTF-8", xml_declaration=True),
            )
        archive.writestr("META-INF/MANIFEST.MF", "allowPivoting=true")


parser = argparse.ArgumentParser()
parser.add_argument("--pilot", type=Path, help="Completed 200-run results directory")
pilot = parser.parse_args().pilot
template = Path(__file__).resolve().parent
out = template
source = (
    template.parents[2]
    / "edge-ai-orchestrator/experiments/results/final_600/run_metrics_long.csv"
)
seed_count = 30
if pilot:
    source = pilot / "run_metrics_long.csv"
    out = pilot / "comparison"
    if out.resolve() == template:
        raise ValueError("Pilot output cannot replace reference graphs")
    seed_count = 10
runs = pd.read_csv(source)
systems = {"LEAST_LOADED": "Least Loaded", "PROPOSED_RISK_AWARE": "Proposed"}
labels = list(systems.values())
scenarios = ["Normal", "CPU load", "RAM pressure", "Network delay", "Node failure"]
lat = "mean_latency_ms"
metrics = [
    lat,
    "sla_violation_rate_pct",
    "migration_count",
    "throughput_tasks_per_sec",
    "recovery_time_ms",
]
data = runs.loc[
    runs.algorithm.isin(systems), ["run_id", "scenario", "seed", "algorithm", *metrics]
].copy()
data["series"] = data.pop("algorithm").map(systems)
data = data.sort_values(["scenario", "seed", "series"]).reset_index(drop=True)
expected = {
    (f"S{i}", seed, label)
    for i in range(1, 6)
    for seed in range(seed_count)
    for label in labels
}
if (
    len(data) != len(expected)
    or set(zip(data.scenario, data.seed, data.series)) != expected
):
    raise ValueError("Incomplete or duplicate scheduler pairs")
out.mkdir(exist_ok=True)
if pilot:
    shutil.copyfile(template / "measured.sps", out / "measured.sps")
assert not data[metrics[:-1]].isna().any().any()
data.to_csv(out / "measured.csv", index=False)
sav = out / "measured.sav"
pyreadstat.write_sav(
    data,
    str(sav),
    file_label=f"Measured scheduler results from {seed_count * 20} runs",
    variable_value_labels={
        "scenario": {f"S{i}": s for i, s in enumerate(scenarios, 1)}
    },
    variable_measure={m: "scale" for m in metrics},
)
check, _ = pyreadstat.read_sav(str(sav))
pd.testing.assert_frame_equal(data, check, check_dtype=False)

# Tuli, Casale and Jennings (2024), PreGAN+, introduction and Fig. 11.
charts = [
    (
        "Mean latency",
        lat,
        "Latency (ms)",
        2,
        "PreGAN+ reports up to 7% shorter response time against its own baselines.",
    ),
    (
        "Response time by scenario",
        lat,
        "Mean response time (ms)",
        1,
        f"Each point averages {seed_count} runs. Lines connect distinct scenarios, not time steps.",
    ),
    (
        "SLA violation rate",
        metrics[1],
        "Missed deadlines (%)",
        2,
        "PreGAN+ reports 5.68% SLO violations on DeFog with different deadlines.",
    ),
    (
        "Task migration count",
        metrics[2],
        "Total migrations",
        0,
        "PreGAN+ reports 13.9% fewer migrations relative to its own study baseline.",
    ),
    (
        "Throughput",
        metrics[3],
        "Tasks per second",
        3,
        "Higher values mean more completed tasks per second.",
    ),
    (
        "Fault recovery time",
        metrics[4],
        "Mean recovery time (ms)",
        2,
        "Only runs with recorded recovery times are included. Missing times are excluded.",
    ),
]
figures = []
colors = ["#2867b2", "#b32342"]
for i, (title, key, axis, places, note) in enumerate(charts, 1):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.82, bottom=0.26)
    fig.text(0.5, 0.92, f"Fig. {i}   {title}", ha="center", weight="bold", fontsize=16)
    direction = "Higher is better" if i == 5 else "Lower is better"
    if i == 4:
        direction += " when service quality is comparable"
    fig.text(
        0.5, 0.855, direction, ha="center", weight="bold", color="#146352", fontsize=12
    )
    ax.set_ylabel(axis, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#d1d7de")
    ax.set_axisbelow(True)
    if i == 2:
        for j, label in enumerate(labels):
            vals = data[data.series == label].groupby("scenario")[key].mean()
            ax.plot(
                range(5),
                vals,
                marker=["o", "D"][j],
                linestyle=["--", "-"][j],
                color=colors[j],
                label=label,
                lw=2,
            )
        ax.set_xticks(range(5), scenarios)
        ax.legend(frameon=False, ncol=2, loc="upper left")
        ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.15))
    else:
        groups = data.groupby("series")[key]
        vals = (groups.sum() if i == 4 else groups.mean()).reindex(labels)
        ticks = (
            [f"{label} (n = {groups.count()[label]})" for label in labels]
            if i == 6
            else labels
        )
        bars = ax.bar(ticks, vals, width=0.48, color=colors)
        ax.bar_label(bars, fmt=f"%.{places}f", padding=5, weight="bold", fontsize=12)
        ax.set_ylim(0, max(1, vals.max() * 1.2))
        for pos, missing in enumerate(vals.isna()):
            if missing:
                ax.text(
                    pos,
                    0.05,
                    "No timed recoveries",
                    ha="center",
                    transform=ax.get_xaxis_transform(),
                )
    fig.text(0.5, 0.125, note, ha="center", fontsize=10)
    footer = (
        "Literature context only   |   Tuli et al. (2024), different testbed and workload"
        if i in [1, 3, 4]
        else "Oxford-IIIT Pet   |   Recorded project runs only"
    )
    fig.text(0.5, 0.065, footer, ha="center", color="#455569", fontsize=10)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    figures.append((title, buf.getvalue()))
    plt.close(fig)
save_viewer(out, figures)
