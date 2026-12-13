* ==========================================================================.
* Edge-AI Orchestrator: Matched Repeated-Measures Statistical Analysis.
* Experimental unit: paired_block_id (matched scenario x seed block).
* Within-subject factor: algorithm (ROUND_ROBIN, LEAST_LOADED, FIXED_THRESHOLD, PROPOSED_RISK_AWARE).
* Between-block factor: scenario (S1-S5).
* Missing values (e.g., recovery metrics in S1-S4 without recovery events) remain SYSMIS.
* ==========================================================================.

GET DATA /TYPE=TXT /FILE='edge_ai_spss_wide.csv'
 /DELIMITERS="," /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /QUALIFIER='"'
 /VARIABLES=paired_block_id A24
 seed F8.0
 scenario A8
 mean_latency_ms_ROUND_ROBIN F12.3
 mean_latency_ms_LEAST_LOADED F12.3
 mean_latency_ms_FIXED_THRESHOLD F12.3
 mean_latency_ms_PROPOSED_RISK_AWARE F12.3
 median_latency_ms_ROUND_ROBIN F12.3
 median_latency_ms_LEAST_LOADED F12.3
 median_latency_ms_FIXED_THRESHOLD F12.3
 median_latency_ms_PROPOSED_RISK_AWARE F12.3
 p95_latency_ms_ROUND_ROBIN F12.3
 p95_latency_ms_LEAST_LOADED F12.3
 p95_latency_ms_FIXED_THRESHOLD F12.3
 p95_latency_ms_PROPOSED_RISK_AWARE F12.3
 throughput_tasks_per_sec_ROUND_ROBIN F12.4
 throughput_tasks_per_sec_LEAST_LOADED F12.4
 throughput_tasks_per_sec_FIXED_THRESHOLD F12.4
 throughput_tasks_per_sec_PROPOSED_RISK_AWARE F12.4
 completion_rate_pct_ROUND_ROBIN F8.2
 completion_rate_pct_LEAST_LOADED F8.2
 completion_rate_pct_FIXED_THRESHOLD F8.2
 completion_rate_pct_PROPOSED_RISK_AWARE F8.2
 sla_violation_rate_pct_ROUND_ROBIN F8.2
 sla_violation_rate_pct_LEAST_LOADED F8.2
 sla_violation_rate_pct_FIXED_THRESHOLD F8.2
 sla_violation_rate_pct_PROPOSED_RISK_AWARE F8.2
 recovery_time_ms_ROUND_ROBIN F12.3
 recovery_time_ms_LEAST_LOADED F12.3
 recovery_time_ms_FIXED_THRESHOLD F12.3
 recovery_time_ms_PROPOSED_RISK_AWARE F12.3
 recovery_success_rate_pct_ROUND_ROBIN F8.2
 recovery_success_rate_pct_LEAST_LOADED F8.2
 recovery_success_rate_pct_FIXED_THRESHOLD F8.2
 recovery_success_rate_pct_PROPOSED_RISK_AWARE F8.2
 cpu_utilization_pct_ROUND_ROBIN F8.2
 cpu_utilization_pct_LEAST_LOADED F8.2
 cpu_utilization_pct_FIXED_THRESHOLD F8.2
 cpu_utilization_pct_PROPOSED_RISK_AWARE F8.2
 memory_usage_mb_ROUND_ROBIN F12.2
 memory_usage_mb_LEAST_LOADED F12.2
 memory_usage_mb_FIXED_THRESHOLD F12.2
 memory_usage_mb_PROPOSED_RISK_AWARE F12.2
 replication_overhead_ms_ROUND_ROBIN F12.3
 replication_overhead_ms_LEAST_LOADED F12.3
 replication_overhead_ms_FIXED_THRESHOLD F12.3
 replication_overhead_ms_PROPOSED_RISK_AWARE F12.3
 mean_accuracy_pct_ROUND_ROBIN F8.2
 mean_accuracy_pct_LEAST_LOADED F8.2
 mean_accuracy_pct_FIXED_THRESHOLD F8.2
 mean_accuracy_pct_PROPOSED_RISK_AWARE F8.2
 actual_inference_count_ROUND_ROBIN F8.0
 actual_inference_count_LEAST_LOADED F8.0
 actual_inference_count_FIXED_THRESHOLD F8.0
 actual_inference_count_PROPOSED_RISK_AWARE F8.0.
EXECUTE.

VARIABLE LABELS
 paired_block_id 'Matched Scenario-Seed Block'
 seed 'Reproducible Seed'
 scenario 'Experimental Fault Scenario (S1-S5)'.

* --- Analysis for mean_latency_ms ---.
DESCRIPTIVES VARIABLES=mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for median_latency_ms ---.
DESCRIPTIVES VARIABLES=median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for p95_latency_ms ---.
DESCRIPTIVES VARIABLES=p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for throughput_tasks_per_sec ---.
DESCRIPTIVES VARIABLES=throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for completion_rate_pct ---.
DESCRIPTIVES VARIABLES=completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for sla_violation_rate_pct ---.
DESCRIPTIVES VARIABLES=sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for cpu_utilization_pct ---.
DESCRIPTIVES VARIABLES=cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for memory_usage_mb ---.
DESCRIPTIVES VARIABLES=memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

* --- Analysis for mean_accuracy_pct ---.
DESCRIPTIVES VARIABLES=mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.

GLM mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE BY scenario
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(scenario*algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm*scenario) TYPE=LINE ERRORBAR=CI.

GRAPH /ERRORBAR(CI 95)=mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE.

NPAR TESTS /FRIEDMAN
 mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.

SORT CASES BY scenario seed.
SPLIT FILE LAYERED BY scenario.

DESCRIPTIVES VARIABLES=mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN mean_latency_ms_ROUND_ROBIN mean_latency_ms_LEAST_LOADED mean_latency_ms_FIXED_THRESHOLD mean_latency_ms_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN median_latency_ms_ROUND_ROBIN median_latency_ms_LEAST_LOADED median_latency_ms_FIXED_THRESHOLD median_latency_ms_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN p95_latency_ms_ROUND_ROBIN p95_latency_ms_LEAST_LOADED p95_latency_ms_FIXED_THRESHOLD p95_latency_ms_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN throughput_tasks_per_sec_ROUND_ROBIN throughput_tasks_per_sec_LEAST_LOADED throughput_tasks_per_sec_FIXED_THRESHOLD throughput_tasks_per_sec_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN completion_rate_pct_ROUND_ROBIN completion_rate_pct_LEAST_LOADED completion_rate_pct_FIXED_THRESHOLD completion_rate_pct_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN sla_violation_rate_pct_ROUND_ROBIN sla_violation_rate_pct_LEAST_LOADED sla_violation_rate_pct_FIXED_THRESHOLD sla_violation_rate_pct_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN cpu_utilization_pct_ROUND_ROBIN cpu_utilization_pct_LEAST_LOADED cpu_utilization_pct_FIXED_THRESHOLD cpu_utilization_pct_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN memory_usage_mb_ROUND_ROBIN memory_usage_mb_LEAST_LOADED memory_usage_mb_FIXED_THRESHOLD memory_usage_mb_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
DESCRIPTIVES VARIABLES=mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
NPAR TESTS /FRIEDMAN mean_accuracy_pct_ROUND_ROBIN mean_accuracy_pct_LEAST_LOADED mean_accuracy_pct_FIXED_THRESHOLD mean_accuracy_pct_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
SPLIT FILE OFF.

* --- Recovery analysis for recovery_time_ms (complete recovery blocks only, no zero-imputation) ---.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_time_ms_ROUND_ROBIN) AND NOT MISSING(recovery_time_ms_LEAST_LOADED) AND NOT MISSING(recovery_time_ms_FIXED_THRESHOLD) AND NOT MISSING(recovery_time_ms_PROPOSED_RISK_AWARE)).
DESCRIPTIVES VARIABLES=recovery_time_ms_ROUND_ROBIN recovery_time_ms_LEAST_LOADED recovery_time_ms_FIXED_THRESHOLD recovery_time_ms_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_time_ms_ROUND_ROBIN) AND NOT MISSING(recovery_time_ms_LEAST_LOADED) AND NOT MISSING(recovery_time_ms_FIXED_THRESHOLD) AND NOT MISSING(recovery_time_ms_PROPOSED_RISK_AWARE)).
EXAMINE VARIABLES=recovery_time_ms_ROUND_ROBIN recovery_time_ms_LEAST_LOADED recovery_time_ms_FIXED_THRESHOLD recovery_time_ms_PROPOSED_RISK_AWARE /PLOT BOXPLOT NPPLOT /STATISTICS DESCRIPTIVES /CINTERVAL 95.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_time_ms_ROUND_ROBIN) AND NOT MISSING(recovery_time_ms_LEAST_LOADED) AND NOT MISSING(recovery_time_ms_FIXED_THRESHOLD) AND NOT MISSING(recovery_time_ms_PROPOSED_RISK_AWARE)).
GLM recovery_time_ms_ROUND_ROBIN recovery_time_ms_LEAST_LOADED recovery_time_ms_FIXED_THRESHOLD recovery_time_ms_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_time_ms_ROUND_ROBIN) AND NOT MISSING(recovery_time_ms_LEAST_LOADED) AND NOT MISSING(recovery_time_ms_FIXED_THRESHOLD) AND NOT MISSING(recovery_time_ms_PROPOSED_RISK_AWARE)).
GRAPH /ERRORBAR(CI 95)=recovery_time_ms_ROUND_ROBIN recovery_time_ms_LEAST_LOADED recovery_time_ms_FIXED_THRESHOLD recovery_time_ms_PROPOSED_RISK_AWARE.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_time_ms_ROUND_ROBIN) AND NOT MISSING(recovery_time_ms_LEAST_LOADED) AND NOT MISSING(recovery_time_ms_FIXED_THRESHOLD) AND NOT MISSING(recovery_time_ms_PROPOSED_RISK_AWARE)).
NPAR TESTS /FRIEDMAN recovery_time_ms_ROUND_ROBIN recovery_time_ms_LEAST_LOADED recovery_time_ms_FIXED_THRESHOLD recovery_time_ms_PROPOSED_RISK_AWARE /MISSING=LISTWISE.

* --- Recovery analysis for recovery_success_rate_pct (complete recovery blocks only, no zero-imputation) ---.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_success_rate_pct_ROUND_ROBIN) AND NOT MISSING(recovery_success_rate_pct_LEAST_LOADED) AND NOT MISSING(recovery_success_rate_pct_FIXED_THRESHOLD) AND NOT MISSING(recovery_success_rate_pct_PROPOSED_RISK_AWARE)).
DESCRIPTIVES VARIABLES=recovery_success_rate_pct_ROUND_ROBIN recovery_success_rate_pct_LEAST_LOADED recovery_success_rate_pct_FIXED_THRESHOLD recovery_success_rate_pct_PROPOSED_RISK_AWARE /STATISTICS=MEAN STDDEV MIN MAX.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_success_rate_pct_ROUND_ROBIN) AND NOT MISSING(recovery_success_rate_pct_LEAST_LOADED) AND NOT MISSING(recovery_success_rate_pct_FIXED_THRESHOLD) AND NOT MISSING(recovery_success_rate_pct_PROPOSED_RISK_AWARE)).
EXAMINE VARIABLES=recovery_success_rate_pct_ROUND_ROBIN recovery_success_rate_pct_LEAST_LOADED recovery_success_rate_pct_FIXED_THRESHOLD recovery_success_rate_pct_PROPOSED_RISK_AWARE /PLOT BOXPLOT NPPLOT /STATISTICS DESCRIPTIVES /CINTERVAL 95.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_success_rate_pct_ROUND_ROBIN) AND NOT MISSING(recovery_success_rate_pct_LEAST_LOADED) AND NOT MISSING(recovery_success_rate_pct_FIXED_THRESHOLD) AND NOT MISSING(recovery_success_rate_pct_PROPOSED_RISK_AWARE)).
GLM recovery_success_rate_pct_ROUND_ROBIN recovery_success_rate_pct_LEAST_LOADED recovery_success_rate_pct_FIXED_THRESHOLD recovery_success_rate_pct_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR=CI.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_success_rate_pct_ROUND_ROBIN) AND NOT MISSING(recovery_success_rate_pct_LEAST_LOADED) AND NOT MISSING(recovery_success_rate_pct_FIXED_THRESHOLD) AND NOT MISSING(recovery_success_rate_pct_PROPOSED_RISK_AWARE)).
GRAPH /ERRORBAR(CI 95)=recovery_success_rate_pct_ROUND_ROBIN recovery_success_rate_pct_LEAST_LOADED recovery_success_rate_pct_FIXED_THRESHOLD recovery_success_rate_pct_PROPOSED_RISK_AWARE.
TEMPORARY.
SELECT IF (NOT MISSING(recovery_success_rate_pct_ROUND_ROBIN) AND NOT MISSING(recovery_success_rate_pct_LEAST_LOADED) AND NOT MISSING(recovery_success_rate_pct_FIXED_THRESHOLD) AND NOT MISSING(recovery_success_rate_pct_PROPOSED_RISK_AWARE)).
NPAR TESTS /FRIEDMAN recovery_success_rate_pct_ROUND_ROBIN recovery_success_rate_pct_LEAST_LOADED recovery_success_rate_pct_FIXED_THRESHOLD recovery_success_rate_pct_PROPOSED_RISK_AWARE /MISSING=LISTWISE.
