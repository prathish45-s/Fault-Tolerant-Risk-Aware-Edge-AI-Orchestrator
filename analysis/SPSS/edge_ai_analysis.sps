* Edge-AI matched repeated-measures analysis.
* Import edge_ai_wide_format.csv. Rows are paired seed/scenario blocks.
* The factors are scenario_id and algorithm. Missing recovery time stays system-missing.

GET DATA /TYPE=TEXT /FILE='edge_ai_wide_format.csv'
 /DELIMITERS="," /ARRANGEMENT=DELIMITED /FIRSTCASE=2
 /VARIABLES=paired_block_id A20 seed F8.0 scenario_id A5
 mean_e2e_latency_ms_ROUND_ROBIN F12.2
 mean_e2e_latency_ms_LEAST_LOADED F12.2
 mean_e2e_latency_ms_FIXED_THRESHOLD F12.2
 mean_e2e_latency_ms_PROPOSED_RISK_AWARE F12.2.
EXE.

DESCRIPTIVES VARIABLES=mean_e2e_latency_ms_ROUND_ROBIN
 mean_e2e_latency_ms_LEAST_LOADED mean_e2e_latency_ms_FIXED_THRESHOLD
 mean_e2e_latency_ms_PROPOSED_RISK_AWARE
 /STATISTICS=MEAN STDDEV MIN MAX.

EXAMINE VARIABLES=mean_e2e_latency_ms_ROUND_ROBIN
 mean_e2e_latency_ms_LEAST_LOADED mean_e2e_latency_ms_FIXED_THRESHOLD
 mean_e2e_latency_ms_PROPOSED_RISK_AWARE
 /PLOT BOXPLOT HISTOGRAM NPPLOT
 /STATISTICS DESCRIPTIVES /CINTERVAL 95.

GLM mean_e2e_latency_ms_ROUND_ROBIN mean_e2e_latency_ms_LEAST_LOADED
 mean_e2e_latency_ms_FIXED_THRESHOLD mean_e2e_latency_ms_PROPOSED_RISK_AWARE
 /WSFACTOR=algorithm 4 Polynomial
 /METHOD=SSTYPE(3)
 /EMMEANS=TABLES(algorithm) COMPARE(algorithm) ADJ(BONFERRONI)
 /PRINT=DESCRIPTIVE ETASQ OPOWER
 /PLOT=PROFILE(algorithm) TYPE=LINE ERRORBAR(CI) MEAN.

* GLM reports Mauchly's Test of Sphericity and the repeated-measures ANOVA.
* Read the Greenhouse-Geisser row in Tests of Within-Subjects Effects when
* sphericity is violated; Bonferroni-adjusted pairwise comparisons are above.

NPAR TESTS /FRIEDMAN
 mean_e2e_latency_ms_ROUND_ROBIN mean_e2e_latency_ms_LEAST_LOADED
 mean_e2e_latency_ms_FIXED_THRESHOLD mean_e2e_latency_ms_PROPOSED_RISK_AWARE
 /MISSING=LISTWISE.
