* ==========================================================================.
* Base Paper (PreGAN+, IEEE TMC) vs. Proposed Risk-Aware Edge AI Orchestrator.
* Part 1: Method-Level Cross-Study Comparison Matrix (10 methods).
* Part 2: 150-Block Paired Statistical Comparison vs. PreGAN+ Benchmarks.
* Note: Empty CSV cells remain SYSMIS (never zero-imputed).
* ==========================================================================.

GET DATA /TYPE=TXT /FILE='base_vs_project_comparison_matrix.csv'
 /DELIMITERS="," /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /QUALIFIER='"'
 /VARIABLES=method_id A24
 study_group A20
 study_code F4.0
 is_proposed_model F4.0
 n_runs F8.0
 mean_latency_ms F12.3
 p95_latency_ms F12.3
 lat_red_vs_study_base_pct F8.2
 slo_sla_violation_pct F8.2
 slo_red_vs_study_base_pct F8.2
 fault_detect_acc_pct F8.2
 fault_f1_pct F8.2
 fault_diag_hr100_pct F8.2
 fault_diag_ndcg100_pct F8.2
 task_inference_acc_pct F8.2
 completion_rate_pct F8.2
 s5_recovery_success_pct F8.2
 s5_recovery_time_ms F12.2
 broker_cpu_pct F8.1
 broker_ram_gb F8.2
 overhead_ratio F8.4
 improvement_ratio_pct F8.2
 energy_kwhr F8.4
 notes A80.
EXECUTE.

VALUE LABELS study_code 1 'PreGANPlus_Base_Paper' 2 'Proposed_Project_600Runs'.
MEANS TABLES=lat_red_vs_study_base_pct slo_sla_violation_pct slo_red_vs_study_base_pct
 fault_detect_acc_pct fault_f1_pct task_inference_acc_pct broker_cpu_pct broker_ram_gb BY study_code
 /CELLS=COUNT MEAN STDDEV MIN MAX.

NPAR TESTS /M-W = slo_sla_violation_pct BY study_code(1, 2).

* --- Part 2: Paired Comparison of N=150 Project Blocks vs. PreGAN+ Published Benchmarks ---.
GET DATA /TYPE=TXT /FILE='base_vs_project_paired_spss.csv'
 /DELIMITERS="," /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /QUALIFIER='"'
 /VARIABLES=paired_block_id A24
 seed F8.0
 scenario A8
 rr_mean_latency_ms F12.3
 ll_mean_latency_ms F12.3
 ft_mean_latency_ms F12.3
 prop_mean_latency_ms F12.3
 prop_p95_latency_ms F12.3
 ft_p95_latency_ms F12.3
 rr_sla_viol_pct F8.2
 ll_sla_viol_pct F8.2
 ft_sla_viol_pct F8.2
 prop_sla_viol_pct F8.2
 baseline_acc_pct F8.2
 prop_acc_pct F8.2
 lat_red_vs_ft_pct F10.3
 lat_red_vs_rr_pct F10.3
 p95_red_vs_ft_pct F10.3
 sla_diff_vs_ft_pp F8.2
 sla_diff_vs_rr_pp F8.2
 sla_red_vs_ft_pct F10.3
 sla_red_vs_rr_pct F10.3
 acc_gain_vs_base_pp F8.2
 base_preganplus_rt_gain_pct F8.3
 base_preganplus_slo_pct F8.2
 base_preganplus_slo_gain_pct F8.3.
EXECUTE.

DESCRIPTIVES VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct p95_red_vs_ft_pct
 sla_diff_vs_ft_pp sla_red_vs_ft_pct sla_red_vs_rr_pct acc_gain_vs_base_pp
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct sla_red_vs_ft_pct acc_gain_vs_base_pp BY scenario
 /PLOT BOXPLOT NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

* One-sample & Wilcoxon benchmark tests against PreGAN+ published 7.0% RT gain, 20.8% SLO gain, 5.68% SLO rate.
T-TEST /TESTVAL=7.0 /VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct p95_red_vs_ft_pct.
T-TEST /TESTVAL=20.8 /VARIABLES=sla_red_vs_ft_pct sla_red_vs_rr_pct.
T-TEST /TESTVAL=5.68 /VARIABLES=prop_sla_viol_pct.
NPAR TESTS /WILCOXON=lat_red_vs_ft_pct WITH base_preganplus_rt_gain_pct (PAIRED).
NPAR TESTS /WILCOXON=lat_red_vs_rr_pct WITH base_preganplus_rt_gain_pct (PAIRED).
NPAR TESTS /WILCOXON=sla_red_vs_ft_pct WITH base_preganplus_slo_gain_pct (PAIRED).
NPAR TESTS /WILCOXON=prop_acc_pct WITH baseline_acc_pct (PAIRED).

* Repeated-Measures ANOVA across scenario strata comparing relative improvements.
GLM rr_mean_latency_ms ll_mean_latency_ms ft_mean_latency_ms prop_mean_latency_ms BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=lat_red_vs_ft_pct lat_red_vs_rr_pct p95_red_vs_ft_pct BY scenario.

SORT CASES BY scenario seed.
SPLIT FILE LAYERED BY scenario.
DESCRIPTIVES VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct sla_diff_vs_ft_pp acc_gain_vs_base_pp
 /STATISTICS=MEAN STDDEV MIN MAX.
T-TEST /TESTVAL=7.0 /VARIABLES=lat_red_vs_ft_pct lat_red_vs_rr_pct.
SPLIT FILE OFF.
