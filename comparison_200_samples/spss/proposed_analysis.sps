* Exploratory: group 1 is simulated and group 2 is measured.
GET FILE='D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/comparison_200_samples/spss/comparison.sav'.
TITLE 'PreGAN+ vs Proposed (hypothetical baseline)'.
T-TEST GROUPS=group(1 2) /VARIABLES=mean_latency_ms /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=mean_latency_ms BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(mean_latency_ms) BY group /TITLE='End-to-end response time (ms) - Lower is better - hypothetical baseline'.
T-TEST GROUPS=group(1 2) /VARIABLES=sla_violation_rate_pct /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=sla_violation_rate_pct BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(sla_violation_rate_pct) BY group /TITLE='SLA violation rate (%) - Lower is better - hypothetical baseline'.
T-TEST GROUPS=group(1 2) /VARIABLES=migration_count /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=migration_count BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(migration_count) BY group /TITLE='Recorded migration actions (count) - Lower is better - hypothetical baseline'.
T-TEST GROUPS=group(1 2) /VARIABLES=mean_inference_latency_ms /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=mean_inference_latency_ms BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(mean_inference_latency_ms) BY group /TITLE='Mean inference latency (ms) - Lower is better - hypothetical baseline'.
T-TEST GROUPS=group(1 2) /VARIABLES=throughput_tasks_per_sec /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=throughput_tasks_per_sec BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(throughput_tasks_per_sec) BY group /TITLE='Throughput (tasks/s) - Higher is better - hypothetical baseline'.
T-TEST GROUPS=group(1 2) /VARIABLES=recovery_time_ms /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=recovery_time_ms BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(recovery_time_ms) BY group /TITLE='Successful fault recovery time (ms) - Lower is better - hypothetical baseline'.
T-TEST GROUPS=group(1 2) /VARIABLES=overall_performance_score /MISSING=ANALYSIS /CRITERIA=CI(.95).
EXAMINE VARIABLES=overall_performance_score BY group /PLOT=NPPLOT /STATISTICS=DESCRIPTIVES /CINTERVAL 95.
GRAPH /BAR(SIMPLE)=MEAN(overall_performance_score) BY group /TITLE='Overall performance score (0–100) - Higher is better - hypothetical baseline'.
