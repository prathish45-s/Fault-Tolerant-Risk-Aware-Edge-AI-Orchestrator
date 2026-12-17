"""Convert validated long-format experiment CSV into IBM SPSS wide format, dictionary, and syntax."""

import argparse
import csv
import os
import sys

ALGORITHMS = [
    "ROUND_ROBIN",
    "LEAST_LOADED",
    "FIXED_THRESHOLD",
    "PROPOSED_RISK_AWARE",
]

DEFAULT_OUTCOMES = [
    ("mean_latency_ms", "F12.3", "real", "Mean end-to-end task latency (ms)"),
    ("median_latency_ms", "F12.3", "real", "Median end-to-end task latency (ms)"),
    ("p95_latency_ms", "F12.3", "real", "95th percentile end-to-end task latency (ms)"),
    ("throughput_tasks_per_sec", "F12.4", "real", "Completed tasks divided by run wall-clock duration (tasks/s)"),
    ("completion_rate_pct", "F8.2", "real", "Percentage of submitted tasks completed"),
    ("sla_violation_rate_pct", "F8.2", "real", "Percentage of submitted tasks violating e2e deadline or failing"),
    ("recovery_time_ms", "F12.3", "real", "Arithmetic mean fault-to-restoration duration across successful recoveries (ms); missing if none"),
    ("recovery_success_rate_pct", "F8.2", "real", "Successful recoveries divided by recovery attempts (%); missing if 0 attempts"),
    ("cpu_utilization_pct", "F8.2", "real", "Mean active edge container cgroup CPU utilization (%)"),
    ("memory_usage_mb", "F12.2", "real", "Mean active edge container cgroup memory usage (MiB)"),
    ("replication_overhead_ms", "F12.3", "real", "Sum of redundant unaccepted REPLICATE execution time (ms); missing if no REPLICATE"),
    ("mean_accuracy_pct", "F8.2", "real", "Mean ground-truth top-1 match accuracy across accepted inferences (%)"),
    ("actual_inference_count", "F8.0", "integer", "Count of real PyTorch neural network inferences executed"),
]


def convert_to_spss(long_path, wide_path, dict_path=None, sps_path=None):
    with open(long_path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Long-format CSV is empty: {long_path}")

    sample_row = rows[0]
    scenario_col = "scenario" if "scenario" in sample_row else "scenario_id"
    use_new_schema = "mean_latency_ms" in sample_row

    if use_new_schema:
        outcomes = DEFAULT_OUTCOMES
    else:
        outcomes = [
            ("mean_e2e_latency_ms", "F12.3", "real", "Mean end-to-end task latency (ms)"),
            ("completion_rate_pct", "F8.2", "real", "Completed tasks divided by submitted tasks (%)"),
            ("sla_success_rate_pct", "F8.2", "real", "Tasks completed within deadline (%)"),
            ("recovery_success_rate_pct", "F8.2", "real", "Successful recovery attempts divided by attempts (%)"),
            ("mean_recovery_time_ms", "F12.3", "real", "Fault-to-restored-result duration (ms); missing if none"),
        ]

    blocks = {}
    for row in rows:
        scenario_val = row[scenario_col]
        seed_val = row["seed"]
        block = row.get("paired_block_id") or f"{scenario_val}-seed-{int(seed_val):02d}"
        algorithm = row["algorithm"]
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unexpected algorithm {algorithm!r} in paired block {block!r}")
        values = blocks.setdefault(block, {})
        if algorithm in values:
            raise ValueError(f"Duplicate result for paired block {block!r}, algorithm {algorithm!r}")
        values[algorithm] = row

    for block, values in blocks.items():
        if set(values) != set(ALGORITHMS):
            raise ValueError(
                f"Incomplete paired block {block!r}: expected {ALGORITHMS}, got {sorted(values)}"
            )
        seed_scenarios = {(r["seed"], r[scenario_col]) for r in values.values()}
        if len(seed_scenarios) != 1:
            raise ValueError(f"Paired block {block!r} mixes seeds or scenarios: {seed_scenarios}")

    fieldnames = ["paired_block_id", "seed", "scenario"]
    for outcome, _, _, _ in outcomes:
        for algorithm in ALGORITHMS:
            fieldnames.append(f"{outcome}_{algorithm}")

    os.makedirs(os.path.dirname(os.path.abspath(wide_path)), exist_ok=True)
    sorted_blocks = sorted(
        blocks.items(),
        key=lambda kv: (next(iter(kv[1].values()))[scenario_col], int(next(iter(kv[1].values()))["seed"])),
    )

    with open(wide_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for block, values in sorted_blocks:
            sample = next(iter(values.values()))
            wide = {
                "paired_block_id": block,
                "seed": sample["seed"],
                "scenario": sample[scenario_col],
            }
            for outcome, _, _, _ in outcomes:
                for algorithm in ALGORITHMS:
                    key = f"{outcome}_{algorithm}"
                    wide[key] = values.get(algorithm, {}).get(outcome, "")
            writer.writerow(wide)

    if dict_path:
        os.makedirs(os.path.dirname(os.path.abspath(dict_path)), exist_ok=True)
        dict_rows = [
            {"variable_name": "paired_block_id", "spss_format": "A24", "type": "string", "role": "case_identifier", "missing_rule": "never missing", "description": "Matched scenario/seed experimental block ID"},
            {"variable_name": "seed", "spss_format": "F8.0", "type": "integer", "role": "blocking_factor", "missing_rule": "never missing", "description": "Reproducible random seed controlling workload and algorithm order"},
            {"variable_name": "scenario", "spss_format": "A8", "type": "string", "role": "between_block_factor", "missing_rule": "never missing", "description": "Experimental fault scenario (S1-S5)"},
        ]
        for outcome, fmt, dtype, desc in outcomes:
            for alg in ALGORITHMS:
                dict_rows.append({
                    "variable_name": f"{outcome}_{alg}",
                    "spss_format": fmt,
                    "type": dtype,
                    "role": "within_subject_outcome",
                    "missing_rule": "system-missing (empty cell) when not applicable/unmeasured",
                    "description": f"{desc} under {alg}",
                })
        with open(dict_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["variable_name", "spss_format", "type", "role", "missing_rule", "description"],
            )
            writer.writeheader()
            writer.writerows(dict_rows)

    if sps_path:
        _write_spss_syntax(sps_path, os.path.basename(wide_path), outcomes)

    return len(sorted_blocks), len(fieldnames)


def _write_spss_syntax(sps_path, wide_filename, outcomes):
    var_specs = ["paired_block_id A24", "seed F8.0", "scenario A8"]
    for outcome, fmt, _, _ in outcomes:
        for alg in ALGORITHMS:
            var_specs.append(f"{outcome}_{alg} {fmt}")

    # Primary repeated-measures metrics for full-block parametric + non-parametric tests
    primary_metrics = [
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "throughput_tasks_per_sec",
        "completion_rate_pct",
        "sla_violation_rate_pct",
        "cpu_utilization_pct",
        "memory_usage_mb",
        "mean_accuracy_pct",
    ]
    available = {o[0] for o in outcomes}
    analyzed = [m for m in primary_metrics if m in available]

    lines = [
        "* ==========================================================================.",
        "* Edge-AI Orchestrator: Matched Repeated-Measures Statistical Analysis.",
        "* Experimental unit: paired_block_id (matched scenario x seed block).",
        "* Within-subject factor: algorithm (ROUND_ROBIN, LEAST_LOADED, FIXED_THRESHOLD, PROPOSED_RISK_AWARE).",
        "* Between-block factor: scenario (S1-S5).",
        "* Missing values (e.g., recovery metrics in S1-S4 without recovery events) remain SYSMIS.",
        "* ==========================================================================.",
        "",
        f"GET DATA /TYPE=TXT /FILE='{wide_filename}'",
        " /DELIMITERS=\",\" /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /QUALIFIER='\"'",
        " /VARIABLES=" + "\n ".join(var_specs) + ".",
        "EXECUTE.",
        "",
        "VARIABLE LABELS",
        " paired_block_id 'Matched Scenario-Seed Block'",
        " seed 'Reproducible Seed'",
        " scenario 'Experimental Fault Scenario (S1-S5)'.",
        "",
    ]

    for metric in analyzed:
        cols = [f"{metric}_{alg}" for alg in ALGORITHMS]
        col_block = " ".join(cols)
        lines.extend([
            f"* --- Analysis for {metric} ---.",
            f"DESCRIPTIVES VARIABLES={col_block}",
            " /STATISTICS=MEAN STDDEV MIN MAX.",
            "",
            f"EXAMINE VARIABLES={col_block}",
            " /PLOT BOXPLOT HISTOGRAM NPPLOT",
            " /STATISTICS DESCRIPTIVES /CINTERVAL 95.",
            "",
            f"GLM {col_block}",
            " /WSFACTOR=algorithm 4 Polynomial",
            " /METHOD=SSTYPE(3)",
            " /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)",
            " /PRINT=DESCRIPTIVE ETASQ OPOWER",
            " /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.",
            "",
            f"GLM {col_block} BY scenario",
            " /WSFACTOR=algorithm 4 Polynomial",
            " /METHOD=SSTYPE(3)",
            " /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)",
            " /PRINT=DESCRIPTIVE ETASQ OPOWER",
            " /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.",
            "",
            f"GRAPH /ERRORBAR(CI 95)={col_block}.",
            "",
            "NPAR TESTS /FRIEDMAN",
            f" {col_block}",
            " /MISSING=LISTWISE.",
            "",
        ])

    # Scenario-stratified Friedman and Descriptives
    lines.extend([
        "SORT CASES BY scenario seed.",
        "SPLIT FILE LAYERED BY scenario.",
        "",
    ])
    for metric in analyzed:
        cols = [f"{metric}_{alg}" for alg in ALGORITHMS]
        col_block = " ".join(cols)
        lines.extend([
            f"DESCRIPTIVES VARIABLES={col_block} /STATISTICS=MEAN STDDEV MIN MAX.",
            f"NPAR TESTS /FRIEDMAN {col_block} /MISSING=LISTWISE.",
        ])
    lines.extend([
        "SPLIT FILE OFF.",
        "",
    ])

    # Recovery-specific analysis on blocks where all 4 algorithms have valid recovery observations (e.g., S5)
    for rec_metric in ("recovery_time_ms", "recovery_success_rate_pct"):
        if rec_metric in available:
            cols = [f"{rec_metric}_{alg}" for alg in ALGORITHMS]
            col_block = " ".join(cols)
            cond = " AND ".join(f"NOT MISSING({c})" for c in cols)
            lines.extend([
                f"* --- Recovery analysis for {rec_metric} (complete recovery blocks only, no zero-imputation) ---.",
                "TEMPORARY.",
                f"SELECT IF ({cond}).",
                f"DESCRIPTIVES VARIABLES={col_block} /STATISTICS=MEAN STDDEV MIN MAX.",
                "TEMPORARY.",
                f"SELECT IF ({cond}).",
                f"EXAMINE VARIABLES={col_block} /PLOT BOXPLOT NPPLOT /STATISTICS DESCRIPTIVES /CINTERVAL 95.",
                "TEMPORARY.",
                f"SELECT IF ({cond}).",
                f"GLM {col_block}",
                " /WSFACTOR=algorithm 4 Polynomial",
                " /METHOD=SSTYPE(3)",
                " /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)",
                " /PRINT=DESCRIPTIVE ETASQ OPOWER",
                " /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.",
                "TEMPORARY.",
                f"SELECT IF ({cond}).",
                f"GRAPH /ERRORBAR(CI 95)={col_block}.",
                "TEMPORARY.",
                f"SELECT IF ({cond}).",
                f"NPAR TESTS /FRIEDMAN {col_block} /MISSING=LISTWISE.",
                "",
            ])

    os.makedirs(os.path.dirname(os.path.abspath(sps_path)), exist_ok=True)
    with open(sps_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pos_long", nargs="?", default=None)
    parser.add_argument("pos_wide", nargs="?", default=None)
    parser.add_argument("--long", dest="long_path", default=None)
    parser.add_argument("--wide", dest="wide_path", default=None)
    parser.add_argument("--dict", dest="dict_path", default=None)
    parser.add_argument("--sps", dest="sps_path", default=None)
    args = parser.parse_args()

    long_path = args.long_path or args.pos_long or os.path.join("edge-ai-orchestrator", "experiments", "results", "final_600", "run_metrics_long.csv")
    wide_path = args.wide_path or args.pos_wide or os.path.join("analysis", "my_final_600", "edge_ai_spss_wide.csv")
    block_count, col_count = convert_to_spss(long_path, wide_path, args.dict_path, args.sps_path)
    print(f"Converted {long_path} -> {wide_path} ({block_count} matched blocks, {col_count} columns)")


if __name__ == "__main__":
    main()
