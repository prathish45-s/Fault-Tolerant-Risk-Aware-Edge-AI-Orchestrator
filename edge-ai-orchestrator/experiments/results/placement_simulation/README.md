# Queue-aware placement simulation

Each CSV covers the same 150 scenario and seed pairs. Each row is a burst of 12 requests using the requested models, deadlines and accuracy floors of the accepted proposed tasks in final_600. The original timing and faults are replaced with controlled conditions. These are simulations of placement, separate from the measured SPSS data.

| Scenario | Before mean ms | After mean ms | Before misses | After misses |
|---|---:|---:|---:|---:|
| Normal | 157.08 | 133.95 | 0 | 0 |
| CPU pressure | 152.31 | 127.77 | 9 | 0 |
| RAM pressure | 155.87 | 123.66 | 13 | 0 |
| Network delay | 197.22 | 177.57 | 17 | 0 |
| High-tier worker offline from start | 277.65 | 268.20 | 45 | 21 |

The simulation adds network delay to cumulative model service time per serial worker. It uses the same model registry for prediction and scoring, so this is an internal consistency check. CPU and RAM pressure change telemetry only. The model excludes heartbeat delays, retry costs, transfer overhead beyond the specified network latency, and actual inference. It cannot establish real latency, accuracy, throughput, migration count, recovery performance or superiority over PreGAN+. All 75 extra MobileNet selections met the registry accuracy floor, but may change classification accuracy.

Reproduce from edge-ai-orchestrator in Bash with the project environment activated and Git history available.

```bash
old=$(mktemp -d)
git archive 66c5729 orchestrator config | tar -x -C "$old"
PYTHONPATH="$old" python experiments/placement_replay.py > "$old/before.csv"
python -m experiments.placement_replay > "$old/after.csv"
cmp "$old/before.csv" experiments/results/placement_simulation/before.csv
cmp "$old/after.csv" experiments/results/placement_simulation/after.csv
```
