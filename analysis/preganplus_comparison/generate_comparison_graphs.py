"""Generate Base Paper (PreGAN+) vs. Proposed Project SPSS matrices, syntax, SPSS output, and comparison graphs.

Strictly reads committed 600-run project CSVs (read-only) without modifying
any existing SPSS or experiment dataset files under experiments/results/ or analysis/SPSS/.
All outputs are written into analysis/preganplus_comparison/.
"""

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
import tempfile
import textwrap
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LONG_CSV = os.path.join(
    REPO_ROOT, "edge-ai-orchestrator", "experiments", "results", "final_600", "run_metrics_long.csv"
)
REC_CSV = os.path.join(
    REPO_ROOT, "edge-ai-orchestrator", "experiments", "results", "final_600", "recovery_events.csv"
)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SPSS_PYTHON_DEFAULT = r"C:\Program Files\IBM\SPSS\Statistics\26\Python3\python.exe"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

# Exact values extracted verbatim from PreGANPlus.pdf (Tuli, Casale & Jennings, IEEE TMC)
PREGAN_PUBLISHED = {
    "response_time_reduction_pct": 7.0,
    "energy_reduction_pct": 8.0,
    "slo_reduction_vs_baselines_pct": 15.0,
    "slo_reduction_vs_cmodlb_pregan_pct": 13.4,
    "slo_reduction_vs_cmodlb_preganplus_pct": 20.8,
    "slo_pct": {
        "CMODLB": 7.17,
        "PreGAN": 6.21,
        "PreGAN+": 5.68,
    },
    "table3": {
        "DFTM":    {"acc": 87.31, "f1": 80.54, "hr100": 51.29, "ndcg100": 46.73, "overhead": 0.0413, "impr": 37.83},
        "ECLB":    {"acc": 94.13, "f1": 83.29, "hr100": 49.13, "ndcg100": 52.39, "overhead": 0.1028, "impr": 59.12},
        "PCFT":    {"acc": 89.13, "f1": 84.95, "hr100": 59.82, "ndcg100": 56.71, "overhead": 0.0913, "impr": 68.24},
        "CMODLB":  {"acc": 91.28, "f1": 86.05, "hr100": 63.09, "ndcg100": 54.32, "overhead": 0.2123, "impr": 72.83},
        "PreGAN":  {"acc": 96.35, "f1": 88.68, "hr100": 62.32, "ndcg100": 58.98, "overhead": 0.1617, "impr": 76.05},
        "PreGAN+": {"acc": 98.13, "f1": 90.63, "hr100": 67.28, "ndcg100": 61.09, "overhead": 0.2092, "impr": 90.14},
    },
    "table4_broker_load": {
        "PreGAN":  {"overhead_ratio": 0.1617, "cpu_pct": 28.0, "ram_gb": 4.3},
        "PreGAN+": {"overhead_ratio": 0.2902, "cpu_pct": 56.0, "ram_gb": 16.2},
    },
}


def load_project_stats():
    with open(LONG_CSV, "r", encoding="utf-8") as fh:
        runs = list(csv.DictReader(fh))
    with open(REC_CSV, "r", encoding="utf-8") as fh:
        recs = list(csv.DictReader(fh))

    def mean_ci(vals):
        m = statistics.fmean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        ci = 1.96 * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return m, sd, ci

    by_alg = defaultdict(list)
    by_sa = defaultdict(list)
    blocks = defaultdict(dict)
    for r in runs:
        by_alg[r["algorithm"]].append(r)
        by_sa[(r["scenario"], r["algorithm"])].append(r)
        blocks[r["paired_block_id"]][r["algorithm"]] = r

    overall = {}
    for alg, rows in by_alg.items():
        rt = [float(x["recovery_time_ms"]) for x in rows if x["recovery_time_ms"] != ""]
        rsr = [float(x["recovery_success_rate_pct"]) for x in rows if x["recovery_success_rate_pct"] != ""]
        overall[alg] = {
            "mean_latency_ms": mean_ci([float(x["mean_latency_ms"]) for x in rows]),
            "median_latency_ms": mean_ci([float(x["median_latency_ms"]) for x in rows]),
            "p95_latency_ms": mean_ci([float(x["p95_latency_ms"]) for x in rows]),
            "sla_viol_pct": mean_ci([float(x["sla_violation_rate_pct"]) for x in rows]),
            "throughput": mean_ci([float(x["throughput_tasks_per_sec"]) for x in rows]),
            "accuracy_pct": mean_ci([float(x["mean_accuracy_pct"]) for x in rows]),
            "completion_pct": mean_ci([float(x["completion_rate_pct"]) for x in rows]),
            "cpu_pct": mean_ci([float(x["cpu_utilization_pct"]) for x in rows]),
            "recovery_time_ms": mean_ci(rt) if rt else (None, 0.0, 0.0),
            "recovery_success_pct": mean_ci(rsr) if rsr else (None, 0.0, 0.0),
        }

    by_scenario = {}
    for (sc, alg), rows in by_sa.items():
        rt = [float(x["recovery_time_ms"]) for x in rows if x["recovery_time_ms"] != ""]
        rsr = [float(x["recovery_success_rate_pct"]) for x in rows if x["recovery_success_rate_pct"] != ""]
        by_scenario[(sc, alg)] = {
            "mean_latency_ms": mean_ci([float(x["mean_latency_ms"]) for x in rows]),
            "p95_latency_ms": mean_ci([float(x["p95_latency_ms"]) for x in rows]),
            "sla_viol_pct": mean_ci([float(x["sla_violation_rate_pct"]) for x in rows]),
            "throughput": mean_ci([float(x["throughput_tasks_per_sec"]) for x in rows]),
            "accuracy_pct": mean_ci([float(x["mean_accuracy_pct"]) for x in rows]),
            "recovery_time_ms": mean_ci(rt) if rt else (None, 0.0, 0.0),
            "recovery_success_pct": mean_ci(rsr) if rsr else (None, 0.0, 0.0),
        }

    return runs, recs, overall, by_scenario, blocks


def _fmt(val, decimals=4):
    if val is None:
        return ""
    return f"{val:.{decimals}f}"


def export_base_vs_project_spss(overall, by_scenario, blocks):
    """Export SPSS-ready Base Paper vs. Proposed Project matrices, dictionary, and SPSS syntax."""
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Unified Method-Level Comparison Matrix (PreGAN+ 6 methods + Project 4 algorithms + S4 highlight)
    matrix_path = os.path.join(OUT_DIR, "base_vs_project_comparison_matrix.csv")
    matrix_cols = [
        "method_id",
        "study_group",
        "study_code",
        "is_proposed_model",
        "n_runs",
        "mean_latency_ms",
        "p95_latency_ms",
        "lat_red_vs_study_base_pct",
        "slo_sla_violation_pct",
        "slo_red_vs_study_base_pct",
        "fault_detect_acc_pct",
        "fault_f1_pct",
        "fault_diag_hr100_pct",
        "fault_diag_ndcg100_pct",
        "task_inference_acc_pct",
        "completion_rate_pct",
        "s5_recovery_success_pct",
        "s5_recovery_time_ms",
        "broker_cpu_pct",
        "broker_ram_gb",
        "overhead_ratio",
        "improvement_ratio_pct",
        "energy_kwhr",
        "notes",
    ]

    prop_lat = overall["PROPOSED_RISK_AWARE"]["mean_latency_ms"][0]
    rr_lat = overall["ROUND_ROBIN"]["mean_latency_ms"][0]
    ft_lat = overall["FIXED_THRESHOLD"]["mean_latency_ms"][0]
    prop_sla = overall["PROPOSED_RISK_AWARE"]["sla_viol_pct"][0]
    ft_sla = overall["FIXED_THRESHOLD"]["sla_viol_pct"][0]

    matrix_rows = []
    for name in ("DFTM", "ECLB", "PCFT", "CMODLB", "PreGAN", "PreGAN+"):
        t3 = PREGAN_PUBLISHED["table3"][name]
        t4 = PREGAN_PUBLISHED["table4_broker_load"].get(name, {})
        slo_val = PREGAN_PUBLISHED["slo_pct"].get(name)
        lat_red = PREGAN_PUBLISHED["response_time_reduction_pct"] if name == "PreGAN+" else None
        slo_red = (
            PREGAN_PUBLISHED["slo_reduction_vs_cmodlb_preganplus_pct"]
            if name == "PreGAN+"
            else (PREGAN_PUBLISHED["slo_reduction_vs_cmodlb_pregan_pct"] if name == "PreGAN" else None)
        )
        energy_val = 8.8721 if name == "PreGAN+" else (9.0121 if name == "PreGAN" else None)
        matrix_rows.append({
            "method_id": name,
            "study_group": "PreGANPlus_Base",
            "study_code": 1,
            "is_proposed_model": 1 if name in ("PreGAN", "PreGAN+") else 0,
            "n_runs": 5,
            "mean_latency_ms": "",
            "p95_latency_ms": "",
            "lat_red_vs_study_base_pct": _fmt(lat_red, 2),
            "slo_sla_violation_pct": _fmt(slo_val, 2),
            "slo_red_vs_study_base_pct": _fmt(slo_red, 2),
            "fault_detect_acc_pct": _fmt(t3["acc"], 2),
            "fault_f1_pct": _fmt(t3["f1"], 2),
            "fault_diag_hr100_pct": _fmt(t3["hr100"], 2),
            "fault_diag_ndcg100_pct": _fmt(t3["ndcg100"], 2),
            "task_inference_acc_pct": "",
            "completion_rate_pct": "",
            "s5_recovery_success_pct": "",
            "s5_recovery_time_ms": "",
            "broker_cpu_pct": _fmt(t4.get("cpu_pct"), 1),
            "broker_ram_gb": _fmt(t4.get("ram_gb"), 2),
            "overhead_ratio": _fmt(t4.get("overhead_ratio", t3["overhead"]), 4),
            "improvement_ratio_pct": _fmt(t3["impr"], 2),
            "energy_kwhr": _fmt(energy_val, 4),
            "notes": "DeFog 16-RPi 100x300s intervals (Tuli et al., IEEE TMC)",
        })

    for alg in ("ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD", "PROPOSED_RISK_AWARE"):
        ov = overall[alg]
        s5 = by_scenario[("S5", alg)]
        lat_red = 100.0 * (1.0 - ov["mean_latency_ms"][0] / ft_lat) if alg == "PROPOSED_RISK_AWARE" else (100.0 * (1.0 - ov["mean_latency_ms"][0] / ft_lat) if alg != "FIXED_THRESHOLD" else 0.0)
        sla_red = 100.0 * (1.0 - ov["sla_viol_pct"][0] / ft_sla) if alg != "FIXED_THRESHOLD" else 0.0
        matrix_rows.append({
            "method_id": alg,
            "study_group": "Proposed_Project",
            "study_code": 2,
            "is_proposed_model": 1 if alg == "PROPOSED_RISK_AWARE" else 0,
            "n_runs": 150,
            "mean_latency_ms": _fmt(ov["mean_latency_ms"][0], 3),
            "p95_latency_ms": _fmt(ov["p95_latency_ms"][0], 3),
            "lat_red_vs_study_base_pct": _fmt(lat_red, 2),
            "slo_sla_violation_pct": _fmt(ov["sla_viol_pct"][0], 2),
            "slo_red_vs_study_base_pct": _fmt(sla_red, 2),
            "fault_detect_acc_pct": "",
            "fault_f1_pct": "",
            "fault_diag_hr100_pct": "",
            "fault_diag_ndcg100_pct": "",
            "task_inference_acc_pct": _fmt(ov["accuracy_pct"][0], 2),
            "completion_rate_pct": _fmt(ov["completion_pct"][0], 2),
            "s5_recovery_success_pct": _fmt(s5["recovery_success_pct"][0], 2),
            "s5_recovery_time_ms": _fmt(s5["recovery_time_ms"][0], 2),
            "broker_cpu_pct": "",
            "broker_ram_gb": "",
            "overhead_ratio": "",
            "improvement_ratio_pct": "",
            "energy_kwhr": "",
            "notes": "final_600 S1-S5 PyTorch Oxford-IIIT Pet (energy NULL=not_measured)",
        })

    with open(matrix_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=matrix_cols)
        w.writeheader()
        w.writerows(matrix_rows)

    # 2. Paired SPSS Wide Benchmark Matrix (N=150 blocks comparing Project vs PreGAN+ published targets)
    paired_path = os.path.join(OUT_DIR, "base_vs_project_paired_spss.csv")
    paired_cols = [
        "paired_block_id",
        "seed",
        "scenario",
        "rr_mean_latency_ms",
        "ll_mean_latency_ms",
        "ft_mean_latency_ms",
        "prop_mean_latency_ms",
        "prop_p95_latency_ms",
        "ft_p95_latency_ms",
        "rr_sla_viol_pct",
        "ll_sla_viol_pct",
        "ft_sla_viol_pct",
        "prop_sla_viol_pct",
        "baseline_acc_pct",
        "prop_acc_pct",
        "lat_red_vs_ft_pct",
        "lat_red_vs_rr_pct",
        "p95_red_vs_ft_pct",
        "sla_diff_vs_ft_pp",
        "sla_diff_vs_rr_pp",
        "sla_red_vs_ft_pct",
        "sla_red_vs_rr_pct",
        "acc_gain_vs_base_pp",
        "base_preganplus_rt_gain_pct",
        "base_preganplus_slo_pct",
        "base_preganplus_slo_gain_pct",
    ]
    paired_rows = []
    sorted_blocks = sorted(
        blocks.items(),
        key=lambda kv: (next(iter(kv[1].values()))["scenario"], int(next(iter(kv[1].values()))["seed"])),
    )
    for block_id, algs in sorted_blocks:
        rr = algs["ROUND_ROBIN"]
        ll = algs["LEAST_LOADED"]
        ft = algs["FIXED_THRESHOLD"]
        pr = algs["PROPOSED_RISK_AWARE"]

        rr_l, ft_l, pr_l = float(rr["mean_latency_ms"]), float(ft["mean_latency_ms"]), float(pr["mean_latency_ms"])
        ft_p95, pr_p95 = float(ft["p95_latency_ms"]), float(pr["p95_latency_ms"])
        rr_s, ft_s, pr_s = float(rr["sla_violation_rate_pct"]), float(ft["sla_violation_rate_pct"]), float(pr["sla_violation_rate_pct"])
        base_acc, pr_acc = float(rr["mean_accuracy_pct"]), float(pr["mean_accuracy_pct"])

        paired_rows.append({
            "paired_block_id": block_id,
            "seed": rr["seed"],
            "scenario": rr["scenario"],
            "rr_mean_latency_ms": _fmt(rr_l, 3),
            "ll_mean_latency_ms": _fmt(float(ll["mean_latency_ms"]), 3),
            "ft_mean_latency_ms": _fmt(ft_l, 3),
            "prop_mean_latency_ms": _fmt(pr_l, 3),
            "prop_p95_latency_ms": _fmt(pr_p95, 3),
            "ft_p95_latency_ms": _fmt(ft_p95, 3),
            "rr_sla_viol_pct": _fmt(rr_s, 2),
            "ll_sla_viol_pct": _fmt(float(ll["sla_violation_rate_pct"]), 2),
            "ft_sla_viol_pct": _fmt(ft_s, 2),
            "prop_sla_viol_pct": _fmt(pr_s, 2),
            "baseline_acc_pct": _fmt(base_acc, 2),
            "prop_acc_pct": _fmt(pr_acc, 2),
            "lat_red_vs_ft_pct": _fmt(100.0 * (ft_l - pr_l) / ft_l, 3),
            "lat_red_vs_rr_pct": _fmt(100.0 * (rr_l - pr_l) / rr_l, 3),
            "p95_red_vs_ft_pct": _fmt(100.0 * (ft_p95 - pr_p95) / ft_p95, 3),
            "sla_diff_vs_ft_pp": _fmt(ft_s - pr_s, 2),
            "sla_diff_vs_rr_pp": _fmt(rr_s - pr_s, 2),
            "sla_red_vs_ft_pct": _fmt(100.0 * (ft_s - pr_s) / ft_s, 3) if ft_s > 0 else "",
            "sla_red_vs_rr_pct": _fmt(100.0 * (rr_s - pr_s) / rr_s, 3) if rr_s > 0 else "",
            "acc_gain_vs_base_pp": _fmt(pr_acc - base_acc, 2),
            "base_preganplus_rt_gain_pct": "7.000",
            "base_preganplus_slo_pct": "5.68",
            "base_preganplus_slo_gain_pct": "20.800",
        })

    with open(paired_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=paired_cols)
        w.writeheader()
        w.writerows(paired_rows)

    # 3. Variable Dictionary for SPSS Comparison Matrices
    dict_path = os.path.join(OUT_DIR, "base_vs_project_variable_dictionary.csv")
    dict_entries = [
        ("paired_block_id", "A24", "string", "Matched scenario x seed experimental block ID (N=150)"),
        ("seed", "F8.0", "integer", "Random seed (0-29)"),
        ("scenario", "A8", "string", "Fault scenario (S1-S5)"),
        ("rr_mean_latency_ms", "F12.3", "real", "Project ROUND_ROBIN mean latency (ms)"),
        ("ll_mean_latency_ms", "F12.3", "real", "Project LEAST_LOADED mean latency (ms)"),
        ("ft_mean_latency_ms", "F12.3", "real", "Project FIXED_THRESHOLD mean latency (ms)"),
        ("prop_mean_latency_ms", "F12.3", "real", "Project PROPOSED_RISK_AWARE mean latency (ms)"),
        ("prop_p95_latency_ms", "F12.3", "real", "Project PROPOSED_RISK_AWARE 95th-percentile latency (ms)"),
        ("ft_p95_latency_ms", "F12.3", "real", "Project FIXED_THRESHOLD 95th-percentile latency (ms)"),
        ("rr_sla_viol_pct", "F8.2", "real", "Project ROUND_ROBIN SLA violation rate (%)"),
        ("ll_sla_viol_pct", "F8.2", "real", "Project LEAST_LOADED SLA violation rate (%)"),
        ("ft_sla_viol_pct", "F8.2", "real", "Project FIXED_THRESHOLD SLA violation rate (%)"),
        ("prop_sla_viol_pct", "F8.2", "real", "Project PROPOSED_RISK_AWARE SLA violation rate (%)"),
        ("baseline_acc_pct", "F8.2", "real", "Project baseline inference accuracy (%)"),
        ("prop_acc_pct", "F8.2", "real", "Project PROPOSED_RISK_AWARE inference accuracy (%)"),
        ("lat_red_vs_ft_pct", "F10.3", "real", "Latency reduction of PROPOSED_RISK_AWARE vs FIXED_THRESHOLD (%)"),
        ("lat_red_vs_rr_pct", "F10.3", "real", "Latency reduction of PROPOSED_RISK_AWARE vs ROUND_ROBIN (%)"),
        ("p95_red_vs_ft_pct", "F10.3", "real", "Tail P95 latency reduction of PROPOSED_RISK_AWARE vs FIXED_THRESHOLD (%)"),
        ("sla_diff_vs_ft_pp", "F8.2", "real", "Absolute SLA violation reduction vs FIXED_THRESHOLD (percentage points)"),
        ("sla_diff_vs_rr_pp", "F8.2", "real", "Absolute SLA violation reduction vs ROUND_ROBIN (percentage points)"),
        ("sla_red_vs_ft_pct", "F10.3", "real", "Relative SLA reduction vs FIXED_THRESHOLD (%); SYSMIS when ft_sla_viol_pct==0"),
        ("sla_red_vs_rr_pct", "F10.3", "real", "Relative SLA reduction vs ROUND_ROBIN (%); SYSMIS when rr_sla_viol_pct==0"),
        ("acc_gain_vs_base_pp", "F8.2", "real", "Inference accuracy gain of PROPOSED_RISK_AWARE over baselines (pp)"),
        ("base_preganplus_rt_gain_pct", "F8.3", "real", "Published PreGAN+ response-time reduction benchmark (7.0%, p. 2)"),
        ("base_preganplus_slo_pct", "F8.2", "real", "Published PreGAN+ SLO violation benchmark (5.68%, p. 13)"),
        ("base_preganplus_slo_gain_pct", "F8.3", "real", "Published PreGAN+ SLO reduction benchmark vs CMODLB (20.8%, p. 13)"),
    ]
    with open(dict_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["variable_name", "spss_format", "type", "description"])
        w.writeheader()
        for vname, fmt, dtype, desc in dict_entries:
            w.writerow({"variable_name": vname, "spss_format": fmt, "type": dtype, "description": desc})

    # 4. IBM SPSS Syntax (.sps) comparing Base Paper (PreGAN+) & Project Metrics
    sps_path = os.path.join(OUT_DIR, "base_vs_project_spss_analysis.sps")
    sps_lines = [
        "* ==========================================================================.",
        "* Base Paper (PreGAN+, IEEE TMC) vs. Proposed Risk-Aware Edge AI Orchestrator.",
        "* Part 1: Method-Level Cross-Study Comparison Matrix (10 methods).",
        "* Part 2: 150-Block Paired Statistical Comparison vs. PreGAN+ Benchmarks.",
        "* Note: Empty CSV cells remain SYSMIS (never zero-imputed).",
        "* ==========================================================================.",
        "",
        "GET DATA /TYPE=TXT /FILE='base_vs_project_comparison_matrix.csv'",
        " /DELIMITERS=\",\" /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /QUALIFIER='\"'",
        " /VARIABLES=method_id A24",
        " study_group A20",
        " study_code F4.0",
        " is_proposed_model F4.0",
        " n_runs F8.0",
        " mean_latency_ms F12.3",
        " p95_latency_ms F12.3",
        " lat_red_vs_study_base_pct F8.2",
        " slo_sla_violation_pct F8.2",
        " slo_red_vs_study_base_pct F8.2",
        " fault_detect_acc_pct F8.2",
        " fault_f1_pct F8.2",
        " fault_diag_hr100_pct F8.2",
        " fault_diag_ndcg100_pct F8.2",
        " task_inference_acc_pct F8.2",
        " completion_rate_pct F8.2",
        " s5_recovery_success_pct F8.2",
        " s5_recovery_time_ms F12.2",
        " broker_cpu_pct F8.1",
        " broker_ram_gb F8.2",
        " overhead_ratio F8.4",
        " improvement_ratio_pct F8.2",
        " energy_kwhr F8.4",
        " notes A80.",
        "EXECUTE.",
        "",
        "VALUE LABELS study_code 1 'PreGANPlus_Base_Paper' 2 'Proposed_Project_600Runs'.",
        "MEANS TABLES=lat_red_vs_study_base_pct slo_sla_violation_pct slo_red_vs_study_base_pct",
        " fault_detect_acc_pct fault_f1_pct task_inference_acc_pct broker_cpu_pct broker_ram_gb BY study_code",
        " /CELLS=COUNT MEAN STDDEV MIN MAX.",
        "",
        "NPAR TESTS /M-W = slo_sla_violation_pct BY study_code(1, 2).",
        "",
        "* --- Part 2: Paired Comparison of N=150 Project Blocks vs. PreGAN+ Published Benchmarks ---.",
        "GET DATA /TYPE=TXT /FILE='base_vs_project_paired_spss.csv'",
        " /DELIMITERS=\",\" /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /QUALIFIER='\"'",
        " /VARIABLES=paired_block_id A24",
        " seed F8.0",
        " scenario A8",
        " rr_mean_latency_ms F12.3",
        " ll_mean_latency_ms F12.3",
        " ft_mean_latency_ms F12.3",
        " prop_mean_latency_ms F12.3",
        " prop_p95_latency_ms F12.3",
        " ft_p95_latency_ms F12.3",
        " rr_sla_viol_pct F8.2",
        " ll_sla_viol_pct F8.2",
        " ft_sla_viol_pct F8.2",
        " prop_sla_viol_pct F8.2",
        " baseline_acc_pct F8.2",
        " prop_acc_pct F8.2",
        " lat_red_vs_ft_pct F10.3",
        " lat_red_vs_rr_pct F10.3",
        " p95_red_vs_ft_pct F10.3",
        " sla_diff_vs_ft_pp F8.2",
        " sla_diff_vs_rr_pp F8.2",
        " sla_red_vs_ft_pct F10.3",
        " sla_red_vs_rr_pct F10.3",
        " acc_gain_vs_base_pp F8.2",
        " base_preganplus_rt_gain_pct F8.3",
        " base_preganplus_slo_pct F8.2",
        " base_preganplus_slo_gain_pct F8.3.",
        "EXECUTE.",
        "",
        "DESCRIPTIVES VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct p95_red_vs_ft_pct",
        " sla_diff_vs_ft_pp sla_red_vs_ft_pct sla_red_vs_rr_pct acc_gain_vs_base_pp",
        " /STATISTICS=MEAN STDDEV MIN MAX.",
        "",
        "EXAMINE VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct sla_red_vs_ft_pct acc_gain_vs_base_pp BY scenario",
        " /PLOT BOXPLOT NPPLOT",
        " /STATISTICS DESCRIPTIVES /CINTERVAL 95.",
        "",
        "* One-sample & Wilcoxon benchmark tests against PreGAN+ published 7.0% RT gain, 20.8% SLO gain, 5.68% SLO rate.",
        "T-TEST /TESTVAL=7.0 /VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct p95_red_vs_ft_pct.",
        "T-TEST /TESTVAL=20.8 /VARIABLES=sla_red_vs_ft_pct sla_red_vs_rr_pct.",
        "T-TEST /TESTVAL=5.68 /VARIABLES=prop_sla_viol_pct.",
        "NPAR TESTS /WILCOXON=lat_red_vs_ft_pct WITH base_preganplus_rt_gain_pct (PAIRED).",
        "NPAR TESTS /WILCOXON=lat_red_vs_rr_pct WITH base_preganplus_rt_gain_pct (PAIRED).",
        "NPAR TESTS /WILCOXON=sla_red_vs_ft_pct WITH base_preganplus_slo_gain_pct (PAIRED).",
        "NPAR TESTS /WILCOXON=prop_acc_pct WITH baseline_acc_pct (PAIRED).",
        "",
        "* Repeated-Measures ANOVA across scenario strata comparing relative improvements.",
        "GLM rr_mean_latency_ms ll_mean_latency_ms ft_mean_latency_ms prop_mean_latency_ms BY scenario",
        " /WSFACTOR=algorithm 4 Polynomial",
        " /METHOD=SSTYPE(3)",
        " /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)",
        " /PRINT=DESCRIPTIVE ETASQ OPOWER",
        " /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.",
        "",
        "GRAPH /ERRORBAR(CI 95)=lat_red_vs_ft_pct lat_red_vs_rr_pct p95_red_vs_ft_pct BY scenario.",
        "",
        "SORT CASES BY scenario seed.",
        "SPLIT FILE LAYERED BY scenario.",
        "DESCRIPTIVES VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct sla_diff_vs_ft_pp acc_gain_vs_base_pp",
        " /STATISTICS=MEAN STDDEV MIN MAX.",
        "T-TEST /TESTVAL=7.0 /VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct.",
        "SPLIT FILE OFF.",
        "",
    ]
    with open(sps_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sps_lines))

    return [matrix_path, paired_path, dict_path, sps_path]


def execute_spss_comparison(sps_path, spss_python=SPSS_PYTHON_DEFAULT):
    """Run base_vs_project_spss_analysis.sps inside IBM SPSS Statistics 26 Python engine if available."""
    if not os.path.isfile(spss_python):
        return "SKIPPED", []

    out_dir = os.path.dirname(os.path.abspath(sps_path))
    spv_out = os.path.join(out_dir, "base_vs_project_spss_output.spv")
    html_out = os.path.join(out_dir, "base_vs_project_spss_output.html")
    txt_out = os.path.join(out_dir, "base_vs_project_spss_output.txt")

    runner_code = """
import os, spss
out_dir = r'''__OUT_DIR__'''
sps_path = r'''__SPS_PATH__'''
spss.StartSPSS()
spss.Submit("CD '" + out_dir + "'.")
spss.Submit("OMS /DESTINATION FORMAT=SPV OUTFILE='" + os.path.join(out_dir, "base_vs_project_spss_output.spv") + "'.")
spss.Submit("OMS /DESTINATION FORMAT=HTML OUTFILE='" + os.path.join(out_dir, "base_vs_project_spss_output.html") + "'.")
spss.Submit("OMS /DESTINATION FORMAT=TEXT OUTFILE='" + os.path.join(out_dir, "base_vs_project_spss_output.txt") + "'.")
with open(sps_path, "r", encoding="utf-8") as fh:
    raw = fh.read().replace("\\r\\n", "\\n")
executed = 0
failures = []
for idx, chunk in enumerate(raw.split(".\\n")):
    cmd = chunk.strip()
    if not cmd:
        continue
    lines = [ln for ln in cmd.splitlines() if ln.strip() and not ln.lstrip().startswith("*")]
    if not lines:
        continue
    full_cmd = "\\n".join(lines).rstrip(".") + "."
    executed += 1
    try:
        spss.Submit(full_cmd)
    except Exception as exc:
        failures.append((idx, lines[0], repr(exc), spss.GetLastErrorMessage()))
spss.Submit("OMSEND.")
spss.StopSPSS()
print("SPSS_COMPARISON_EXECUTED:", executed, "FAILURES:", len(failures))
for fail in failures:
    print("FAIL:", fail)
if failures:
    raise SystemExit(1)
""".replace("__OUT_DIR__", out_dir).replace("__SPS_PATH__", sps_path)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(runner_code)
        tmp_path = tmp.name

    try:
        res = subprocess.run([spss_python, tmp_path], capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            raise RuntimeError(f"IBM SPSS execution failed (exit {res.returncode})")
        for line in res.stdout.splitlines():
            if "SPSS_COMPARISON_EXECUTED:" in line:
                print(line)
        return "EXECUTED", [spv_out, html_out, txt_out]
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def fig1_relative_qos_improvements(overall, by_scenario):
    """Relative latency & SLA/SLO violation reduction (%) vs. evaluated baselines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), gridspec_kw={"wspace": 0.54})

    prop_lat = overall["PROPOSED_RISK_AWARE"]["mean_latency_ms"][0]
    s4_prop_lat = by_scenario[("S4", "PROPOSED_RISK_AWARE")]["mean_latency_ms"][0]
    lat_items = [
        ("PreGAN+ vs. Best Baseline\n(DeFog, 16-RPi paper p. 2)", PREGAN_PUBLISHED["response_time_reduction_pct"], "#2E6F9E"),
        ("Ours vs. LEAST_LOADED\n(Overall S1–S5, N=150)", 100.0 * (1.0 - prop_lat / overall["LEAST_LOADED"]["mean_latency_ms"][0]), "#6BAED6"),
        ("Ours vs. ROUND_ROBIN\n(Overall S1–S5, N=150)", 100.0 * (1.0 - prop_lat / overall["ROUND_ROBIN"]["mean_latency_ms"][0]), "#1B7837"),
        ("Ours vs. FIXED_THRESHOLD\n(Overall S1–S5, N=150)", 100.0 * (1.0 - prop_lat / overall["FIXED_THRESHOLD"]["mean_latency_ms"][0]), "#1B7837"),
        ("Ours vs. FIXED_THRESHOLD\n(S4 Network Fault, N=30)", 100.0 * (1.0 - s4_prop_lat / by_scenario[("S4", "FIXED_THRESHOLD")]["mean_latency_ms"][0]), "#00441B"),
        ("Ours vs. ROUND_ROBIN\n(S4 Network Fault, N=30)", 100.0 * (1.0 - s4_prop_lat / by_scenario[("S4", "ROUND_ROBIN")]["mean_latency_ms"][0]), "#00441B"),
    ]

    y1 = np.arange(len(lat_items))
    vals1 = [x[1] for x in lat_items]
    cols1 = [x[2] for x in lat_items]
    bars1 = ax1.barh(y1, vals1, color=cols1, height=0.60, edgecolor="#222222", linewidth=0.6)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in lat_items])
    ax1.invert_yaxis()
    ax1.set_xlabel("Relative Latency / Response Time Reduction (%)")
    ax1.set_title("(a) Mean Latency Reduction vs. Study Baselines", pad=10)
    ax1.set_xlim(0, 99)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    for bar, v in zip(bars1, vals1):
        ax1.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9.5)

    prop_sla = overall["PROPOSED_RISK_AWARE"]["sla_viol_pct"][0]
    s4_prop_sla = by_scenario[("S4", "PROPOSED_RISK_AWARE")]["sla_viol_pct"][0]
    sla_items = [
        ("PreGAN vs. CMODLB\n(DeFog, paper p. 13)", PREGAN_PUBLISHED["slo_reduction_vs_cmodlb_pregan_pct"], "#4A90C2"),
        ("PreGAN+ vs. Baselines\n(DeFog, paper p. 2)", PREGAN_PUBLISHED["slo_reduction_vs_baselines_pct"], "#2E6F9E"),
        ("PreGAN+ vs. CMODLB\n(DeFog, paper p. 13)", PREGAN_PUBLISHED["slo_reduction_vs_cmodlb_preganplus_pct"], "#1C4E73"),
        ("Ours vs. ROUND_ROBIN\n(Overall S1–S5, N=150)", 100.0 * (1.0 - prop_sla / overall["ROUND_ROBIN"]["sla_viol_pct"][0]), "#41AB5D"),
        ("Ours vs. FIXED_THRESHOLD\n(Overall S1–S5, N=150)", 100.0 * (1.0 - prop_sla / overall["FIXED_THRESHOLD"]["sla_viol_pct"][0]), "#1B7837"),
        ("Ours vs. ROUND_ROBIN\n(S4 Network Fault, N=30)", 100.0 * (1.0 - s4_prop_sla / by_scenario[("S4", "ROUND_ROBIN")]["sla_viol_pct"][0]), "#00441B"),
    ]

    y2 = np.arange(len(sla_items))
    vals2 = [x[1] for x in sla_items]
    cols2 = [x[2] for x in sla_items]
    bars2 = ax2.barh(y2, vals2, color=cols2, height=0.60, edgecolor="#222222", linewidth=0.6)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in sla_items])
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative SLA / SLO Violation Reduction (%)")
    ax2.set_title("(b) SLA/SLO Violation Reduction vs. Study Baselines", pad=10)
    ax2.set_xlim(0, 72)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    for bar, v in zip(bars2, vals2):
        ax2.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9.5)

    p_blue = mpatches.Patch(color="#2E6F9E", label="Base Paper: PreGAN / PreGAN+ (DeFog on 16 RPi, 5 runs)")
    p_green = mpatches.Patch(color="#1B7837", label="Our Project: PROPOSED_RISK_AWARE (Docker PyTorch, 600 runs / N=150 blocks)")
    fig.legend(handles=[p_blue, p_green], loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True)
    fig.suptitle("Normalized QoS Improvements Over Study Baselines: PreGAN+ vs. Proposed Orchestrator", y=1.06, fontsize=13.5, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Note: Relative % reduction is normalized within each study's own testbed and workload (PreGAN+: 300s DeFog intervals; Ours: PyTorch Oxford-IIIT Pet inference under S1–S5 faults).",
        ha="center", fontsize=8.5, color="#555555", style="italic",
    )
    out = os.path.join(OUT_DIR, "fig1_relative_qos_improvements.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_slo_and_latency_comparison(overall, by_scenario):
    """Panel A: SLO/SLA Violation Rates; Panel B: Our S1-S5 Latency + P95 Tail Control."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"wspace": 0.28})

    labels_a = [
        "CMODLB",
        "PreGAN",
        "PreGAN+",
        "FIXED_THR",
        "ROUND_ROB",
        "PROPOSED",
        "LEAST_LD",
        "ROUND_ROB",
        "FIXED_THR",
        "PROPOSED",
    ]
    vals_a = [
        PREGAN_PUBLISHED["slo_pct"]["CMODLB"],
        PREGAN_PUBLISHED["slo_pct"]["PreGAN"],
        PREGAN_PUBLISHED["slo_pct"]["PreGAN+"],
        overall["FIXED_THRESHOLD"]["sla_viol_pct"][0],
        overall["ROUND_ROBIN"]["sla_viol_pct"][0],
        overall["PROPOSED_RISK_AWARE"]["sla_viol_pct"][0],
        overall["LEAST_LOADED"]["sla_viol_pct"][0],
        by_scenario[("S4", "ROUND_ROBIN")]["sla_viol_pct"][0],
        by_scenario[("S4", "FIXED_THRESHOLD")]["sla_viol_pct"][0],
        by_scenario[("S4", "PROPOSED_RISK_AWARE")]["sla_viol_pct"][0],
    ]
    errs_a = [
        0.0, 0.0, 0.0,
        overall["FIXED_THRESHOLD"]["sla_viol_pct"][2],
        overall["ROUND_ROBIN"]["sla_viol_pct"][2],
        overall["PROPOSED_RISK_AWARE"]["sla_viol_pct"][2],
        overall["LEAST_LOADED"]["sla_viol_pct"][2],
        by_scenario[("S4", "ROUND_ROBIN")]["sla_viol_pct"][2],
        by_scenario[("S4", "FIXED_THRESHOLD")]["sla_viol_pct"][2],
        by_scenario[("S4", "PROPOSED_RISK_AWARE")]["sla_viol_pct"][2],
    ]
    colors_a = [
        "#8DA0CB", "#4A90C2", "#1C4E73",
        "#D95F02", "#E6AB02", "#1B7837", "#66A61E",
        "#E6AB02", "#D95F02", "#00441B",
    ]
    x_a = np.array([0, 1, 2, 3.6, 4.6, 5.6, 6.6, 8.2, 9.2, 10.2])
    bars = ax1.bar(x_a, vals_a, yerr=errs_a, capsize=3.5, width=0.76, color=colors_a, edgecolor="#222222", linewidth=0.6, error_kw={"elinewidth": 1.1, "ecolor": "#222222"})
    ax1.axvline(2.8, color="#666666", linestyle="--", linewidth=1.1)
    ax1.axvline(7.4, color="#666666", linestyle=":", linewidth=1.1)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, rotation=32, ha="right", fontsize=8.8)
    ax1.set_ylabel("SLO / SLA Violation Rate (%)")
    ax1.set_title("(a) SLO Violations (PreGAN+) vs. Our SLA Violations (±95% CI)", pad=10)
    ax1.set_ylim(0, 57)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    for b, v, err in zip(bars, vals_a, errs_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + err + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.text(1.0, 52.0, "PreGAN+ Paper\n(DeFog 300s tasks)", ha="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF3FA", edgecolor="#4A90C2"))
    ax1.text(5.1, 52.0, "Ours: Overall S1–S5\n(N=150 blocks)", ha="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF8E9", edgecolor="#1B7837"))
    ax1.text(9.2, 52.0, "Ours: S4 Network Fault\n(N=30 blocks)", ha="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF8E9", edgecolor="#00441B"))

    scenarios = ["S1", "S2", "S3", "S4", "S5"]
    algs = ["ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD", "PROPOSED_RISK_AWARE"]
    alg_colors = ["#E6AB02", "#66A61E", "#D95F02", "#1B7837"]
    x_b = np.arange(len(scenarios))
    w = 0.19
    for idx, (alg, col) in enumerate(zip(algs, alg_colors)):
        means = [by_scenario[(sc, alg)]["mean_latency_ms"][0] for sc in scenarios]
        cis = [by_scenario[(sc, alg)]["mean_latency_ms"][2] for sc in scenarios]
        offset = (idx - 1.5) * w
        b = ax2.bar(x_b + offset, means, yerr=cis, capsize=2.5, width=w, label=alg, color=col, edgecolor="#222222", linewidth=0.5, error_kw={"elinewidth": 0.9})
        for sc_i, (bar, m, ci) in enumerate(zip(b, means, cis)):
            if scenarios[sc_i] == "S4" and alg in ("ROUND_ROBIN", "FIXED_THRESHOLD", "PROPOSED_RISK_AWARE"):
                ax2.text(bar.get_x() + bar.get_width() / 2, m + ci + 35, f"{m:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            elif alg == "PROPOSED_RISK_AWARE" and scenarios[sc_i] in ("S1", "S5"):
                ax2.text(bar.get_x() + bar.get_width() / 2, m + ci + 35, f"{m:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([
        "S1\n(Normal)", "S2\n(CPU Burn)", "S3\n(RAM 88.5%)", "S4\n(tc netem)", "S5\n(Node Crash)"
    ])
    ax2.set_ylabel("Mean End-to-End Task Latency (ms)")
    ax2.set_title("(b) Our Project Latency by Fault Scenario (N=30/scenario, ±95% CI)", pad=10)
    ax2.set_ylim(0, 2280)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=True)

    callout = (
        "Overall Tail P95 Latency (N=150):\n"
        f"• PROPOSED_RISK_AWARE: {overall['PROPOSED_RISK_AWARE']['p95_latency_ms'][0]:.1f} ms\n"
        f"• LEAST_LOADED: {overall['LEAST_LOADED']['p95_latency_ms'][0]:.1f} ms\n"
        f"• ROUND_ROBIN: {overall['ROUND_ROBIN']['p95_latency_ms'][0]:.1f} ms\n"
        f"• FIXED_THRESHOLD: {overall['FIXED_THRESHOLD']['p95_latency_ms'][0]:.1f} ms\n"
        "RM-ANOVA (GG): F=43.46, p<.001\n"
        "PreGAN+ response-time gain: up to 7%"
    )
    ax2.text(
        0.02, 0.56, callout, transform=ax2.transAxes, fontsize=8.3, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#1B7837", alpha=0.95),
    )

    fig.suptitle("SLA/SLO Violations & Scenario-Stratified Latency: PreGAN+ vs. 600-Run Evaluation", y=1.02, fontsize=13.5, fontweight="bold")
    out = os.path.join(OUT_DIR, "fig2_slo_and_latency_comparison.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_accuracy_broker_and_reliability(overall, by_scenario):
    """Panel A: Fault Classification vs Inference Accuracy; Panel B: Broker Resource Cost; Panel C: S5 Crash Recovery."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 6.0), gridspec_kw={"wspace": 0.44})

    models_a = [
        "DFTM\n(Fault)", "CMODLB\n(Fault)", "PreGAN\n(Fault)", "PreGAN+\n(Fault)",
        "Baselines\n(Pet Cls.)", "PROPOSED\n(Pet Cls.)", "PROPOSED\n(S2 Cls.)"
    ]
    acc_vals = [
        PREGAN_PUBLISHED["table3"]["DFTM"]["acc"],
        PREGAN_PUBLISHED["table3"]["CMODLB"]["acc"],
        PREGAN_PUBLISHED["table3"]["PreGAN"]["acc"],
        PREGAN_PUBLISHED["table3"]["PreGAN+"]["acc"],
        overall["ROUND_ROBIN"]["accuracy_pct"][0],
        overall["PROPOSED_RISK_AWARE"]["accuracy_pct"][0],
        by_scenario[("S2", "PROPOSED_RISK_AWARE")]["accuracy_pct"][0],
    ]
    f1_vals = [
        PREGAN_PUBLISHED["table3"]["DFTM"]["f1"],
        PREGAN_PUBLISHED["table3"]["CMODLB"]["f1"],
        PREGAN_PUBLISHED["table3"]["PreGAN"]["f1"],
        PREGAN_PUBLISHED["table3"]["PreGAN+"]["f1"],
        None, None, None,
    ]
    x1 = np.arange(len(models_a))
    cols_a = ["#9ECAE1", "#6BAED6", "#3182BD", "#08519C", "#FDBE85", "#1B7837", "#00441B"]
    b1 = ax1.bar(x1, acc_vals, width=0.62, color=cols_a, edgecolor="#222222", linewidth=0.6)
    ax1.axvline(3.5, color="#666666", linestyle="--", linewidth=1.0)
    for i, f1 in enumerate(f1_vals):
        if f1 is not None:
            ax1.scatter([i], [f1], color="#D95F02", zorder=5, s=44, marker="D", label="PreGAN+ Paper Fault F1 (%)" if i == 0 else None)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(models_a, rotation=26, ha="right", fontsize=8.4)
    ax1.set_ylabel("Accuracy / F1 Score (%)")
    ax1.set_ylim(75, 104)
    ax1.set_title("(a) Fault Detection vs. Inference Accuracy", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    for bar, v in zip(b1, acc_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax1.text(1.5, 101.5, "PreGAN+ Fault Labels", ha="center", fontsize=8.3, color="#08519C", fontweight="bold")
    ax1.text(5.1, 101.5, "Ours: PyTorch Inference", ha="center", fontsize=8.3, color="#1B7837", fontweight="bold")

    b_labels = ["PreGAN\nBroker", "PreGAN+\nBroker", "Ours\nOrchestrator"]
    cpu_vals = [28.0, 56.0, 0.0]
    ram_vals = [4.3, 16.2, 0.0]
    x2 = np.arange(len(b_labels))
    w2 = 0.34
    bars_cpu = ax2.bar(x2 - w2 / 2, cpu_vals, width=w2, color="#E6550D", edgecolor="#222222", linewidth=0.6, label="Broker CPU Utilization (%)")
    ax2_r = ax2.twinx()
    bars_ram = ax2_r.bar(x2 + w2 / 2, ram_vals, width=w2, color="#3182BD", edgecolor="#222222", linewidth=0.6, label="Broker RAM Usage (GB)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_labels, fontsize=8.8)
    ax2.set_xlim(-0.55, 2.75)
    ax2.set_ylabel("Broker CPU Utilization (%)", color="#E6550D")
    ax2_r.set_ylabel("Broker RAM Usage (GB)", color="#3182BD", labelpad=8)
    ax2.set_ylim(0, 72)
    ax2_r.set_ylim(0, 21)
    ax2.set_title("(b) Broker Resource Cost (Table 4)", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    for b, v in zip(bars_cpu[:2], cpu_vals[:2]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color="#A63603")
    for b, v in zip(bars_ram[:2], ram_vals[:2]):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f} GB", ha="center", fontsize=8.5, fontweight="bold", color="#08519C")
    ax2.text(
        2.05, 31.0,
        "Rule-based risk scorer\n(no GAN/Transformer\ntraining on broker;\noverhead not logged\nin final_600)",
        ha="center", va="center", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EDF8E9", edgecolor="#1B7837"),
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    s5_algs = ["ROUND_\nROBIN", "LEAST_\nLOADED", "FIXED_\nTHRESH", "PROPOSED_\nRISK_AWARE"]
    s5_keys = ["ROUND_ROBIN", "LEAST_LOADED", "FIXED_THRESHOLD", "PROPOSED_RISK_AWARE"]
    rec_succ = [by_scenario[("S5", k)]["recovery_success_pct"][0] for k in s5_keys]
    rec_time = [by_scenario[("S5", k)]["recovery_time_ms"][0] / 1000.0 for k in s5_keys]
    x3 = np.arange(len(s5_algs))
    b3 = ax3.bar(x3, rec_succ, width=0.56, color=["#E6AB02", "#66A61E", "#D95F02", "#1B7837"], edgecolor="#222222", linewidth=0.6)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(s5_algs, fontsize=8.6)
    ax3.set_ylabel("S5 Recovery Success Rate (%)")
    ax3.set_ylim(75, 108)
    ax3.set_title("(c) S5 Sudden Node Crash Recovery (Ours)", pad=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.45)
    ax3.set_axisbelow(True)
    for bar, rs, rt in zip(b3, rec_succ, rec_time):
        ax3.text(bar.get_x() + bar.get_width() / 2, rs + 0.6, f"{rs:.1f}%\n({rt:.2f}s)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.text(
        0.5, 0.04,
        "100.0% task completion across all 7,200 tasks.\nPreGAN+ tests soft faults only (no node crash).",
        transform=ax3.transAxes, ha="center", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#888888", alpha=0.94),
    )

    fig.suptitle("Accuracy, Broker Compute Footprint & Crash Resilience: PreGAN+ vs. Proposed Project", y=1.03, fontsize=13.5, fontweight="bold")
    out = os.path.join(OUT_DIR, "fig3_accuracy_broker_and_reliability.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_comprehensive_study_matrix():
    """Clean wrapped Comparison Matrix comparing PreGAN+ and Proposed Project."""
    fig, ax = plt.subplots(figsize=(18.0, 8.6))
    ax.axis("off")

    columns = [
        "Comparison Dimension",
        "Base Paper: PreGAN+ (IEEE TMC)",
        "Our Project: Risk-Aware Orchestrator",
        "Comparative Trade-off / Advantage",
    ]
    raw_rows = [
        [
            "Experimental Scale &\nBlocking Design",
            "5 runs x 100 intervals (300s/interval; 8h 20m per run across 16 RPi 4B edge nodes).",
            "600 controlled runs (5 scenarios x 30 seeds x 4 algorithms = 150 matched blocks; 7,201 inferences).",
            "Ours runs 120x more trials with randomized matched blocking; PreGAN+ uses longer continuous traces.",
        ],
        [
            "Statistical\nVerification",
            "Descriptive Mean +/- SD and parameter sensitivity sweeps (lambda and xi).",
            "IBM SPSS 26: Mauchly's W, Greenhouse-Geisser RM-ANOVA, Bonferroni pairwise, Friedman, Shapiro-Wilk.",
            "Ours verifies inferential significance and effect sizes (latency p < .001, SLA p < .001, accuracy p = .003).",
        ],
        [
            "AI Workload &\nModel Adaptation",
            "DeFog suite (Yolo, PocketSphinx, Aeneas) with fixed task models (no accuracy-aware switching).",
            "Live fine-tuned PyTorch CNNs (MobileNetV3-Small & ResNet18) on Oxford-IIIT Pet with dynamic selection.",
            "Ours raises task accuracy (+1.89 pp, p = .016 Bonferroni); PreGAN+ covers multi-modal DeFog apps.",
        ],
        [
            "Fault Prediction vs.\nFault Coverage",
            "Neural FPE (GAT + Transformer/GRU, F1 = 0.9063) for soft CPU, RAM, Disk & Network overload (ADE).",
            "Rule-based risk scorer + real cgroup CPU/RAM stress, Linux tc netem (350ms + 3% loss) & docker stop crash.",
            "PreGAN+ predicts soft contention + disk faults; Ours proves recovery under hard container kill (98.7% S5).",
        ],
        [
            "Latency / Response\nImprovement",
            "Up to 7% lower response time than best evaluated baseline (DFTM / CMODLB / ECLB / PCFT).",
            "-45.4% overall vs. FIXED_THRESHOLD (-40.1% vs. RR; -79.2% vs. RR in S4 netem; -58.3% tail P95).",
            "Larger latency protection under severe network degradation (S4) for containerized inference.",
        ],
        [
            "SLA / SLO\nViolations",
            "5.68% SLO violations (13.4% lower for PreGAN and 20.8% lower for PreGAN+ vs. CMODLB's 7.17%).",
            "18.56% overall (-29.1% vs. FIXED_THRESHOLD 26.17%); 19.44% in S4 (-56.0% vs. ROUND_ROBIN 44.17%).",
            "PreGAN+ has lower absolute violation on 300s tasks; Ours shows larger relative gain under S4 faults.",
        ],
        [
            "Broker Resource\nOverhead",
            "Heavy broker load (Table 4): 56% CPU & 16.2 GB RAM for PreGAN+ (28% CPU / 4.3 GB RAM for PreGAN).",
            "Lightweight FastAPI rule-based multi-action coordinator with zero online GAN/Transformer training.",
            "Ours suits resource-constrained brokers; PreGAN+ targets high-capacity broker nodes (Sec. 4.8).",
        ],
        [
            "Energy Consumption\nTelemetry",
            "Estimated via SPEC power models (8.8721 KW-hr; up to 8% energy reduction vs. baselines).",
            "Explicitly NULL ('not_measured') on Windows Docker containers; never zero-imputed or fabricated.",
            "PreGAN+ models energy directly via SPEC curves; Ours restricts metrics to live measured telemetry.",
        ],
    ]

    widths = [20, 40, 44, 42]
    rows = [[textwrap.fill(cell, width=w, break_long_words=False) for cell, w in zip(r, widths)] for r in raw_rows]

    col_widths = [0.15, 0.28, 0.29, 0.28]
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        colWidths=col_widths,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 2.85)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.8)
        cell.PAD = 0.04
        if r == 0:
            cell.set_facecolor("#1C4E73")
            cell.set_text_props(color="white", weight="bold", fontsize=9.8, ha="left")
        else:
            if c == 0:
                cell.set_facecolor("#EBF1F6")
                cell.set_text_props(weight="bold", color="#1A2B3C")
            elif c == 1:
                cell.set_facecolor("#FAFCFF" if r % 2 == 1 else "#F1F7FC")
            elif c == 2:
                cell.set_facecolor("#F8FCF8" if r % 2 == 1 else "#ECF7EC")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F7F7F7")

    ax.set_title(
        "Comprehensive Comparison Matrix: PreGAN+ Base Paper vs. Proposed Risk-Aware Edge AI Orchestrator",
        fontsize=14.0, fontweight="bold", pad=14,
    )
    out = os.path.join(OUT_DIR, "fig4_comprehensive_study_matrix.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description="Generate Base-vs-Project SPSS matrices, execute SPSS comparison, and plot figures.")
    parser.add_argument("--skip-spss", action="store_true", help="Skip running IBM SPSS Statistics 26 even if installed.")
    parser.add_argument("--spss-python", default=SPSS_PYTHON_DEFAULT, help="Path to IBM SPSS Statistics Python 3 executable.")
    args = parser.parse_args()

    runs, recs, overall, by_scenario, blocks = load_project_stats()
    print(f"Loaded {len(runs)} runs, {len(blocks)} matched blocks, {len(recs)} recovery events (read-only).")

    spss_files = export_base_vs_project_spss(overall, by_scenario, blocks)
    for path in spss_files:
        print("Exported:", path)

    spss_status = "SKIPPED"
    spss_outputs = []
    if not args.skip_spss:
        sps_path = spss_files[-1]
        spss_status, spss_outputs = execute_spss_comparison(sps_path, spss_python=args.spss_python)
        for path in spss_outputs:
            print("SPSS Output:", path)
    print(f"SPSS Execution Status: {spss_status}")

    fig_outputs = [
        fig1_relative_qos_improvements(overall, by_scenario),
        fig2_slo_and_latency_comparison(overall, by_scenario),
        fig3_accuracy_broker_and_reliability(overall, by_scenario),
        fig4_comprehensive_study_matrix(),
    ]
    for path in fig_outputs:
        print("Saved:", path)


if __name__ == "__main__":
    main()
