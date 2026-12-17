* Recorded final_600 runs. PreGAN+ literature context only, see project README.
PRESERVE.
SET PRINTBACK=OFF.
OUTPUT NEW.
GET FILE='measured.sav'.
SPLIT FILE OFF.
GRAPH
 /BAR(SIMPLE)=MEAN(mean_latency_ms) BY series
 /TITLE='Mean latency (ms)'.
GRAPH
 /LINE(MULTIPLE)=MEAN(mean_latency_ms) BY scenario BY series
 /TITLE='Response time by scenario (ms)'.
GRAPH
 /BAR(SIMPLE)=MEAN(sla_violation_rate_pct) BY series
 /TITLE='SLA violations (%)'.
GRAPH
 /BAR(SIMPLE)=SUM(migration_count) BY series
 /TITLE='Total task migrations'.
GRAPH
 /BAR(SIMPLE)=MEAN(throughput_tasks_per_sec) BY series
 /TITLE='Throughput (tasks/s)'.
GRAPH
 /BAR(SIMPLE)=MEAN(recovery_time_ms) BY series
 /TITLE='Mean timed recovery (ms)'.
RESTORE.
