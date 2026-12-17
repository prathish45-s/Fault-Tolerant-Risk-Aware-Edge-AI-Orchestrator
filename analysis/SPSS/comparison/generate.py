"""Compare a validated 200-run project dataset with published PreGAN+ context."""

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
            ET.SubElement(
                root, "label"
            ).text = "Proposed and PreGAN+ literature context"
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
parser.add_argument("--pilot", type=Path, help="Completed Windows pilot folder")
pilot = parser.parse_args().pilot
template = Path(__file__).resolve().parent
out = pilot / "comparison" if pilot else template
source = (pilot or template.parent / "final_200") / "run_metrics_long.csv"
runs = pd.read_csv(source)
algorithms = ["ROUND_ROBIN", "FIXED_THRESHOLD", "LEAST_LOADED", "PROPOSED_RISK_AWARE"]
scenarios = ["Normal", "CPU load", "RAM pressure", "Network delay", "Node failure"]
expected = {
    (f"S{i}", seed, a) for i in range(1, 6) for seed in range(10) for a in algorithms
}
if (
    len(runs) != 200
    or runs.run_id.nunique() != 200
    or set(zip(runs.scenario, runs.seed, runs.algorithm)) != expected
    or not runs.task_count.eq(12).all()
):
    raise ValueError(
        "Expected 200 unique runs with all four algorithms, seeds 0-9 and 12 tasks each"
    )
metrics = [
    "mean_latency_ms",
    "sla_violation_rate_pct",
    "migration_count",
    "throughput_tasks_per_sec",
    "recovery_time_ms",
]
project = runs.loc[
    runs.algorithm == "PROPOSED_RISK_AWARE", ["run_id", "scenario", "seed", *metrics]
].copy()
if project[metrics[:-1]].isna().any().any():
    raise ValueError("Missing project measurements")
project["series"] = "Proposed"
project["source_name"] = (
    pilot.name if pilot else "Historical subset of final_600, seeds 0-9"
)
# The published study has no matching seed-level observations.
paper = {
    "series": "PreGAN+",
    "source_name": "Tuli et al. 2024, introduction and Fig. 11, DeFog",
    "paper_slo_pct": 5.68,
    "paper_max_response_reduction_pct": 7.0,
    "paper_migration_reduction_pct": 13.9,
}
data = pd.concat([project, pd.DataFrame([paper])], ignore_index=True).fillna(
    {"scenario": "", "run_id": ""}
)
out.mkdir(exist_ok=True)
if pilot:
    shutil.copyfile(template / "measured.sps", out / "measured.sps")
data.to_csv(out / "measured.csv", index=False)
sav = out / "measured.sav"
pyreadstat.write_sav(
    data,
    str(sav),
    file_label="50 proposed runs and one independent literature summary",
    variable_value_labels={
        "scenario": {f"S{i}": s for i, s in enumerate(scenarios, 1)}
    },
    variable_measure={m: "scale" for m in metrics},
)
check, _ = pyreadstat.read_sav(str(sav))
pd.testing.assert_frame_equal(data, check, check_dtype=False)

charts = [
    (
        "Mean latency",
        "mean_latency_ms",
        "ms",
        2,
        "Up to 7% shorter response time",
        "Relative to the paper's own baselines",
    ),
    (
        "Response time by scenario",
        "mean_latency_ms",
        "ms",
        1,
        None,
        "No matched S1-S5 workload series",
    ),
    (
        "Deadline violations",
        "sla_violation_rate_pct",
        "%",
        2,
        "5.68% SLO violations",
        "DeFog tasks with different deadlines",
    ),
    (
        "Task migrations",
        "migration_count",
        "moves",
        0,
        "13.9% fewer migrations",
        "Relative to the paper's own baseline",
    ),
    (
        "Throughput",
        "throughput_tasks_per_sec",
        "tasks/s",
        3,
        None,
        "No matched Oxford Pet throughput",
    ),
    (
        "Fault recovery time",
        "recovery_time_ms",
        "ms",
        2,
        None,
        "Migration time is a different measure",
    ),
]
figures = []
for i, (title, key, unit, places, reference, detail) in enumerate(charts, 1):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.subplots_adjust(left=0.1, right=0.96, top=0.57, bottom=0.20)
    fig.text(0.05, 0.91, f"{i:02}   {title}", fontsize=18, weight="bold")
    direction = "Higher is better" if i == 5 else "Lower is better"
    if i == 4:
        direction += " at similar service quality"
    fig.text(0.95, 0.92, direction, ha="right", color="#136249", weight="bold")
    groups = project.groupby("scenario")[key]
    values = (groups.sum() if i == 4 else groups.mean()).reindex(
        [f"S{j}" for j in range(1, 6)]
    )
    count = project[key].count()
    value = project[key].sum() if i == 4 else project[key].mean()
    summary = f"{value:,.{places}f} {unit}" if count else "No recorded times"
    if i == 2:
        summary = "10 runs per scenario"
    fig.text(
        0.05, 0.795, "PROPOSED   /   OXFORD-IIIT PET", color="#146569", weight="bold"
    )
    fig.text(0.05, 0.72, summary, fontsize=15, weight="bold")
    fig.text(0.05, 0.66, f"{count} runs with measurements out of 50")
    fig.text(0.51, 0.795, "PreGAN+   /   DEFOG", color="#2b5384", weight="bold")
    fig.text(0.51, 0.72, reference or "No comparable value", fontsize=13, weight="bold")
    fig.text(0.51, 0.66, detail, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae2e6")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_ylabel(f"Proposed ({unit})")
    ax.set_xticks(range(5), scenarios)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, max(1, values.max() * 1.3))
    if i == 1:
        values = pd.Series([project[key].mean()])
        ax.set_xticks([0], ["All five scenarios"])
        ax.set_xlim(-0.9, 0.9)
    if i == 2:
        ax.plot(range(5), values, marker="o", lw=2, color="#146569")
    else:
        ax.bar(range(5), values, color="#146569", width=0.52)
    for x, v in enumerate(values):
        ax.annotate(
            f"{v:,.{places}f}" if pd.notna(v) else "No timing",
            (x, v if pd.notna(v) else 0),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
        )
    fig.text(
        0.05, 0.09, "Project data   /   " + project.source_name.iloc[0], fontsize=9
    )
    fig.text(
        0.05,
        0.045,
        "PreGAN+   /   Tuli et al. (2024), introduction and Fig. 11. Separate experiments with different workloads.",
        fontsize=9,
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    figures.append((title, buf.getvalue()))
    plt.close(fig)
save_viewer(out, figures)
