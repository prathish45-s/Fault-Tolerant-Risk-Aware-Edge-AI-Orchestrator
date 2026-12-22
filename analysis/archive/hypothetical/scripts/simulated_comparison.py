"""Shared group labels and statistical summaries for the comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
SCENARIOS = ["S1", "S2", "S3", "S4", "S5"]
METRICS = {
    "mean_latency_ms": ("End-to-end response time (ms)", "assumed lognormal mean 350 ms and CV 0.40"),
    "sla_violation_rate_pct": ("SLA violation rate (%)", "binomial over 12 tasks with p=0.0568, anchored to the published DeFog SLO aggregate"),
    "migration_count": ("Recorded migration actions (count)", "assumed Poisson rate 0.5 actions per run"),
}
GROUPS = {1: "PreGAN+", 2: "Proposed"}
COLORS = {1: "#A95424", 2: "#235D82"}


def tables(combined, metrics=METRICS, higher_is_better=()):
    descriptive, comparisons, tests, diagnostics = [], [], [], []
    for metric, (label, _) in metrics.items():
        for scenario in [*SCENARIOS, "All"]:
            cohort = combined if scenario == "All" else combined.loc[combined.scenario.eq(scenario)]
            means = {}
            for group, group_label in GROUPS.items():
                x = cohort.loc[cohort.group.eq(group), metric].dropna().to_numpy()
                n = len(x)
                mean = means[group] = float(x.mean()) if n else np.nan
                sd = np.std(x, ddof=1) if n > 1 else np.nan
                sem = sd / np.sqrt(n) if n else np.nan
                margin = stats.t.ppf(.975, n-1) * sem if n > 1 else np.nan
                descriptive.append((metric, label, scenario, group_label, n, x.min() if n else np.nan,
                                    x.max() if n else np.nan, mean, np.median(x) if n else np.nan,
                                    sd, sd**2, sem, mean-margin, mean+margin))
            delta = means[1] - means[2]
            favorable_gap = -delta if metric in higher_is_better else delta
            comparisons.append((metric, label, scenario, means[1], means[2], abs(delta), delta,
                                100 * favorable_gap / means[1] if means[1] else np.nan))
        a = combined.loc[combined.group.eq(1), metric].dropna().to_numpy()
        b = combined.loc[combined.group.eq(2), metric].dropna().to_numpy()
        for group, values in ((1, a), (2, b)):
            sw = stats.shapiro(values) if len(values) >= 3 and np.ptp(values) > 0 else (np.nan, np.nan)
            diagnostics.append((metric, GROUPS[group], sw[0], sw[1]))
        if min(len(a), len(b)) < 2:
            tests.append((metric, label, *([np.nan] * 12)))
            continue
        levene = stats.levene(a, b, center="median")
        welch = stats.ttest_ind(a, b, equal_var=False)
        ci = welch.confidence_interval()
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
        pooled_sd = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
        g = (1 - 3/(4*(len(a)+len(b))-9)) * diff / pooled_sd if pooled_sd else np.nan
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        tests.append((metric, label, levene.statistic, levene.pvalue, welch.statistic, welch.df, welch.pvalue,
                      diff, se, ci.low, ci.high, g, mw.statistic, mw.pvalue))
    g = pd.DataFrame(descriptive, columns=["metric", "label", "scenario", "group", "n", "min", "max", "mean",
                                           "median", "sd", "variance", "se", "ci95_low", "ci95_high"])
    comp = pd.DataFrame(comparisons, columns=["metric", "label", "scenario", "simulated_mean", "measured_mean",
                                             "absolute_gap", "simulated_minus_measured", "illustrative_pct_improvement"])
    t = pd.DataFrame(tests, columns=["metric", "label", "levene_f", "levene_p", "welch_t", "welch_df", "welch_p_two_tailed",
                                      "simulated_minus_measured", "se_difference", "ci95_low", "ci95_high", "hedges_g",
                                      "mann_whitney_u", "mann_whitney_p"])
    pvalues = t.welch_p_two_tailed.to_numpy()
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])]
    adjusted = np.full(len(t), np.nan)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(len(order), 0, -1)))
    t["welch_holm_p"] = adjusted
    t["interpretation"] = "Exploratory simulation only"
    normal = pd.DataFrame(diagnostics, columns=["metric", "group", "shapiro_w", "shapiro_p"])
    return g, comp, t, normal
