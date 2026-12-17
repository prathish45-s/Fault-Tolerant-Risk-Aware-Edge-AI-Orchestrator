* One literature summary and 50 proposed runs. Never pair the two study populations.
PRESERVE.
SET PRINTBACK=OFF.
OUTPUT NEW.
GET FILE='measured.sav'.
SELECT IF (series='Proposed').
EXECUTE.
GRAPH /BAR(SIMPLE)=MEAN(mean_latency_ms) BY series
 /TITLE='Mean latency (ms) - Lower is better'
 /FOOTNOTE='PreGAN+ reports up to 7% shorter response time against its own baselines. Different workloads.'.
GRAPH /LINE(SIMPLE)=MEAN(mean_latency_ms) BY scenario
 /TITLE='Response time (ms) - Lower is better'
 /FOOTNOTE='PreGAN+ has no matched S1-S5 series.'.
GRAPH /BAR(SIMPLE)=MEAN(sla_violation_rate_pct) BY scenario
 /TITLE='SLA violations (%) - Lower is better'
 /FOOTNOTE='PreGAN+ reported 5.68% SLO violations on DeFog under different deadlines.'.
GRAPH /BAR(SIMPLE)=SUM(migration_count) BY scenario
 /TITLE='Task migrations - Lower is better at similar service quality'
 /FOOTNOTE='PreGAN+ reported 13.9% fewer migrations relative to its own baseline.'.
GRAPH /BAR(SIMPLE)=MEAN(throughput_tasks_per_sec) BY scenario
 /TITLE='Throughput (tasks/s) - Higher is better'
 /FOOTNOTE='No matched PreGAN+ throughput measurement.'.
GRAPH /BAR(SIMPLE)=MEAN(recovery_time_ms) BY scenario
 /TITLE='Timed recovery (ms) - Lower is better'
 /FOOTNOTE='Missing times excluded. PreGAN+ migration time measures a different quantity.'.
RESTORE.
