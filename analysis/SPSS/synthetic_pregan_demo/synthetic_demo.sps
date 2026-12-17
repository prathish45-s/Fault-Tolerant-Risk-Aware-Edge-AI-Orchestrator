* Synthetic PreGAN+ placeholder for graph practice only.
GET FILE='synthetic_demo.sav'.
SPLIT FILE OFF.
GRAPH
 /BAR(SIMPLE)=MEAN(mean_latency_ms) BY series
 /TITLE='Mean latency (ms) - synthetic PreGAN+ demo only'.
GRAPH
 /BAR(GROUPED)=MEAN(mean_latency_ms) BY scenario BY series
 /TITLE='Response time by scenario (ms) - synthetic PreGAN+ demo only'.
GRAPH
 /BAR(SIMPLE)=MEAN(sla_violation_rate_pct) BY series
 /TITLE='SLA violations (%) - synthetic PreGAN+ demo only'.
GRAPH
 /BAR(SIMPLE)=SUM(migration_count) BY series
 /TITLE='Total task migrations - synthetic PreGAN+ demo only'.
GRAPH
 /BAR(SIMPLE)=MEAN(throughput_tasks_per_sec) BY series
 /TITLE='Throughput (tasks/s) - synthetic PreGAN+ demo only'.
GRAPH
 /BAR(SIMPLE)=MEAN(recovery_time_ms) BY series
 /TITLE='Mean timed recovery (ms) - synthetic PreGAN+ demo only'.
MEANS TABLES=mean_latency_ms sla_violation_rate_pct migration_count throughput_tasks_per_sec recovery_time_ms BY series /CELLS=MEAN COUNT SUM.
