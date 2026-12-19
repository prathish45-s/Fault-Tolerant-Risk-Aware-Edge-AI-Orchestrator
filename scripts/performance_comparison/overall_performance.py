"""Export measured results versus the preserved hypothetical baseline, including a score."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat

from simulated_comparison import COLORS, GROUPS, ROOT, SCENARIOS, tables
from expand_six_metrics import METRICS as SIX_METRICS, RECOVERY, THROUGHPUT


SCORE = "overall_performance_score"
METRICS = {**SIX_METRICS, SCORE: ("Overall performance score (0–100)", "Equal-weight directional utilities, normalized to the fixed hypothetical baseline means.")}
HIGHER = {THROUGHPUT, SCORE}
BASELINE = ROOT / "preganplus_baseline.csv"
SPSS_PYTHON = Path(r"C:\Program Files\IBM\SPSS\Statistics\26\Python3\python.exe")


def score(data, reference):
    """Use five components for S1–S4 and six for S5, preserving missing values."""
    data = data.copy()
    utilities = pd.DataFrame(index=data.index)
    for metric, r in reference.items():
        if not np.isfinite(r) or r <= 0:
            raise ValueError(f"Invalid normalization reference for {metric}")
        x = data[metric]
        if (x.dropna() < 0).any():
            raise ValueError(f"Negative observation: {metric}")
        utilities[metric] = 100 * (x if metric == THROUGHPUT else r) / (x + r)
    utilities.loc[~data.scenario.eq("S5"), RECOVERY] = np.nan
    data["score_components"] = utilities.count(axis=1)
    expected = np.where(data.scenario.eq("S5"), 6, 5)
    data[SCORE] = utilities.mean(axis=1).where(data.score_components.eq(expected))
    return data


def build_data(measured_path):
    source = pd.read_csv(measured_path)
    baseline = pd.read_csv(BASELINE)
    simulated = baseline.loc[baseline.group.eq(1), ["run_id", "scenario", *SIX_METRICS]].copy()
    if len(simulated) != 200 or not simulated.run_id.is_unique:
        raise ValueError("Expected the preserved 200 simulated baseline observations")
    if not source.algorithm.eq("PROPOSED_RISK_AWARE").all() or not source.run_id.is_unique:
        raise ValueError("Only unique actual Proposed run observations are eligible")
    counts = source.groupby("scenario").size().reindex(SCENARIOS)
    if counts.isna().any() or counts.nunique() != 1:
        raise ValueError("Expected equal numbers of measured runs in all five scenarios")
    audit_path = measured_path.parent / "integrity_validation.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "PASS" or audit.get("run_count") != len(source):
            raise ValueError("Measured run integrity report did not pass")
    else:
        raise ValueError("A verified measured cohort is required")
    measured = source[["run_id", "scenario", *SIX_METRICS]].copy()
    measured["group"] = 2
    measured["observation_source"] = "measured_docker_run"
    simulated["group"] = 1
    simulated["observation_source"] = "simulated_demonstration"
    reference = simulated[list(SIX_METRICS)].mean().to_dict()
    data = pd.concat([simulated, measured], ignore_index=True)
    data["group_label"] = data.group.map(GROUPS)
    result = score(data, reference)
    pd.testing.assert_frame_equal(result.loc[result.group.eq(2), list(SIX_METRICS)].reset_index(drop=True),
                                  measured[list(SIX_METRICS)].reset_index(drop=True), check_dtype=False)
    return result, reference


def comparison_graphs(group_stats, output):
    for metric, (label, _) in METRICS.items():
        fig, ax = plt.subplots(figsize=(7.8, 4.9))
        fig.subplots_adjust(left=.16, right=.94, bottom=.25, top=.78)
        stats_rows = group_stats.loc[group_stats.metric.eq(metric) & group_stats.scenario.eq("All")].set_index("group")
        means = [stats_rows.loc[name, "mean"] for name in GROUPS.values()]
        bars = ax.bar([0, 1], means, color=list(COLORS.values()), width=.55)
        ax.bar_label(bars, labels=[f"{v:.2f}" if np.isfinite(v) else "N/A" for v in means], padding=3)
        ax.set(xticks=[0, 1], xticklabels=[f"{name}\n(n={int(stats_rows.loc[name,'n'])})" for name in GROUPS.values()], ylabel=label)
        ax.margins(y=.2)
        ax.grid(axis="y", alpha=.2)
        if metric == SCORE:
            ax.set_ylim(0, 100)
        direction = "Higher is better" if metric in HIGHER else "Lower is better"
        fig.suptitle(f"{label}\n{direction}", y=.96, fontsize=14)
        fig.text(.5,.035,"Exploratory demonstration. All PreGAN+ observations are hypothetical.", ha="center",fontsize=9)
        for extension in ("png", "pdf"):
            fig.savefig(output / "graphs" / f"{metric}.{extension}", dpi=300)
        plt.close(fig)


def export(measured_path, output, execute_spss=True):
    data, reference = build_data(measured_path)
    output.mkdir(parents=True, exist_ok=False)
    for sub in ("tables", "spss", "graphs"):
        (output / sub).mkdir()
    group_stats, comparisons, tests, normality = tables(data, METRICS, HIGHER)
    data.to_csv(output / "tables/table_1_observations.csv", index=False)
    group_stats.to_csv(output / "tables/table_2_group_statistics.csv", index=False)
    tests.to_csv(output / "tables/table_3_exploratory_tests.csv", index=False)
    comparisons.to_csv(output / "tables/scenario_mean_comparison.csv", index=False)
    normality.to_csv(output / "tables/shapiro_wilk.csv", index=False)
    data.to_csv(output / "spss/comparison.csv", index=False)
    sav = output / "spss/comparison.sav"
    pyreadstat.write_sav(data, str(sav), variable_value_labels={"group": GROUPS},
                        column_labels={metric: label for metric, (label, _) in METRICS.items()})
    restored, _ = pyreadstat.read_sav(str(sav))
    pd.testing.assert_frame_equal(data, restored, check_dtype=False)
    syntax = ["* Exploratory: group 1 is simulated and group 2 is measured.",
              f"GET FILE='{sav.resolve().as_posix().replace(chr(39), chr(39)*2)}'.",
              "TITLE 'PreGAN+ vs Proposed (hypothetical baseline)'."]
    for metric, (label, _) in METRICS.items():
        direction = "Higher is better" if metric in HIGHER else "Lower is better"
        counts = data.groupby("group")[metric].count().reindex([1, 2], fill_value=0)
        if counts.min() >= 2:
            syntax += [f"T-TEST GROUPS=group(1 2) /VARIABLES={metric} /MISSING=ANALYSIS /CRITERIA=CI(.95).",
                       f"EXAMINE VARIABLES={metric} BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95."]
        else:
            syntax.append(f"* {metric}: comparative tests require at least two observations in each group.")
        syntax.append(f"GRAPH /BAR(SIMPLE)=MEAN({metric}) BY group /TITLE='{label} - {direction} - hypothetical baseline'.")
    (output / "spss/proposed_analysis.sps").write_text("\n".join(syntax)+"\n", encoding="utf-8")
    n_simulated, n_measured = data.group.value_counts().reindex([1, 2]).tolist()
    (output / "normalization.json").write_text(json.dumps({"reference_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
        "reference_means": reference, "measured_runs": n_measured, "simulated_runs": n_simulated,
        "metric_weights": "Equal within the applicable scenario"}, indent=2), encoding="utf-8")

    summary = comparisons.loc[comparisons.scenario.eq("All")].set_index("metric")
    comparison_graphs(group_stats, output)
    spv = False
    if execute_spss and SPSS_PYTHON.is_file():
        with (output / "spss/execution.log").open("w", encoding="utf-8") as log:
            subprocess.run([str(SPSS_PYTHON), "-u", str(ROOT / "run_spss.py"), str(output / "spss")],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        output_file = output / "spss/proposed_analysis.spv"
        spv = output_file.is_file()
        log_text = (output / "spss/execution.log").read_text(encoding="utf-8", errors="replace")
        if not spv or "Error #" in log_text or "Finished writing SPSS output" not in log_text:
            raise RuntimeError("IBM SPSS reported an incomplete analysis. Review spss/execution.log")
        with ZipFile(output_file) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("IBM SPSS output failed archive validation")
    report = ["# Seven-metric exploratory comparison", "", f"{n_measured} measured Proposed observations and {n_simulated} simulated PreGAN+ observations.", "",
              "The overall performance score (OPS) ranges from 0 to 100. For a lower-is-better metric, utility is `100 × r/(r+x)` and for throughput it is `100 × x/(r+x)`. Here `r` is that metric's fixed mean in the previously preserved hypothetical PreGAN+ group, and `x` is the run's metric. Each utility is 50 when `x = r`; group means can differ from 50 because the transform is nonlinear. Equal-weight utilities are averaged over five components for S1–S4 and six for S5. Scores with missing required components are undefined. Higher scores are better. Image classification accuracy is reported separately.", "",
              "| Metric | PreGAN+ mean | Proposed mean |", "| --- | ---: | ---: |"]
    for metric, row in summary.iterrows():
        report.append(f"| {row.label} | {row.simulated_mean:.3f} | {row.measured_mean:.3f} |")
    accuracy = pd.read_csv(measured_path, usecols=["mean_accuracy_pct"]).mean_accuracy_pct
    report += ["", f"Measured image classification accuracy averaged {accuracy.mean():.2f}% across {accuracy.count()} runs with recorded accuracy. The hypothetical baseline has no classification-prediction evidence.", "",
               "The baseline is hypothetical, score weights are a design choice, and all tests are exploratory. The same normalization is reused for every future optimized run. The score may be sensitive to correlated metrics and recovery missingness.", "",
               f"IBM SPSS output generated: {'yes' if spv else 'no'}. The CSV, SAV, and SPS files are available in `spss/`."]
    (output / "README.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(summary[["label", "simulated_mean", "measured_mean"]].to_string(index=False))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-spss", action="store_true")
    args = parser.parse_args()
    export(args.measured.resolve(), args.output.resolve(), not args.skip_spss)
