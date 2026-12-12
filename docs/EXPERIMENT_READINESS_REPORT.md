# Experiment Readiness Report

## Readiness decision

- **Live recovery actions:** all five passed the final real Docker/inference
  suite. See [LIVE_RECOVERY_VALIDATION.md](./LIVE_RECOVERY_VALIDATION.md).
- **Inference benchmark:** eight CPU/CUDA host/container configurations passed
  100 measured inferences each. See
  [INFERENCE_BENCHMARK_REPORT.md](./INFERENCE_BENCHMARK_REPORT.md).
- **Small matched-matrix pipeline:** passed for 20 runs, one seed, and one
  actual inference per run.
- **Full 600-run experiment:** **not started**. The official legacy runner and
  mixed root CSV history are not publication-ready; do not use them to launch
  the full matrix without correcting and revalidating the pipeline.
- **Statistical conclusions:** none. No significance claims are supported by
  the current data.

## Planned experiment matrix

The planned design is five scenarios × 30 matched seeds × four algorithms =
**600 algorithm runs**. Each block pairs all four algorithms for the same
scenario and seed; algorithm order should be randomized within each block.

| Scenario | Planned condition |
|---|---|
| S1 | Normal operation |
| S2 | CPU overload |
| S3 | RAM pressure |
| S4 | Network degradation |
| S5 | Sudden node failure |

Algorithms: `ROUND_ROBIN`, `LEAST_LOADED`, `FIXED_THRESHOLD`, and
`PROPOSED_RISK_AWARE`. The 600-run matrix was deliberately not launched.

## Small-matrix validation

**Command used:**

```powershell
Set-Location edge-ai-orchestrator
& '..\.venv\Scripts\python.exe' experiments\validated_smoke_matrix.py `
  --seed 42 --tasks-per-run 1
```

**Result:** 20/20 runs completed with actual inference; 5 paired
scenario/seed blocks each contained the four algorithms. The validator checked
unique run IDs, matching seed/scenario/algorithm membership, unique execution
attempt IDs, completed attempt statuses, non-null and ordered execution
timestamps, and run-level metrics against linked task and recovery records.
The matrix produced zero recovery-event rows because no run required recovery;
no recovery rows were fabricated.

The S5 smoke condition uses the orchestrator's application-level `stop_node`
fault injection. The separate live MIGRATE test stopped an actual Docker
container and observed heartbeat timeout and re-execution. The smoke matrix is
schema/pipeline evidence, not a full fault-severity or performance study.

**Evidence:** [smoke-validation/](../edge-ai-orchestrator/experiments/results/smoke-validation/),
including `run_metrics_long.csv`, `task_events.csv`,
`recovery_events.csv`, and `validation.json`.

**Integrity recheck command and result:**

```powershell
Set-Location edge-ai-orchestrator
@'
from experiments.validated_smoke_matrix import validate_csv_integrity
validate_csv_integrity("experiments/results/smoke-validation", 42, 1)
'@ | & '..\.venv\Scripts\python.exe' -
```

Result: passed. SPSS conversion was run for both the existing seed-0 long file
and the seed-42 smoke file; each output has five paired rows, one for each
scenario, with the four algorithm results in each block:

- [edge_ai_wide_format.csv](../analysis/SPSS/edge_ai_wide_format.csv) — five
  seed-0 blocks.
- [edge_ai_wide_format_smoke_seed42.csv](../analysis/SPSS/edge_ai_wide_format_smoke_seed42.csv)
  — five seed-42 blocks.

## Existing root CSV audit

The root experiment CSVs contain mixed legacy experiment and live-action
validation records. They must not be presented as one clean publication
dataset.

| File | Current observed contents | Assessment |
|---|---|---|
| `experiments/results/run_metrics_long.csv` | 20 unique runs, seed 0; all five scenarios and four algorithms; each run ID has one linked task row. | Matched legacy smoke data, not the 600-run study. |
| `experiments/results/task_events.csv` | 55 rows: 20 legacy experiment rows plus live-action attempt rows. Twenty rows lack execution-attempt IDs; 25 rows lack completion timestamps. | Mixed history; do not infer missing IDs/times. |
| `experiments/results/recovery_events.csv` | Six records; five successful; one has no fault timestamp. None of the six recovery records has a run ID in `run_metrics_long.csv`. | Includes actual recovery events, but not linked to the run-level dataset. |

The final live MIGRATE run appended a real fault, detection, decision, execution,
and restoration event. Historical gaps were left unchanged; no timestamps,
recovery rows, or accuracy values were fabricated.

Run-level metrics in the isolated seed-42 smoke output are recalculated and
asserted against its task and recovery rows. The mixed root-level CSVs do not
pass that same end-to-end linkage requirement and should not be used for
publication analysis.

## Legacy full-runner blocker

`edge-ai-orchestrator/experiments/experiment_framework.py` remains
unvalidated and must not be used for the 600 runs yet:

- It submits `/tmp/dog.jpg`, which is not the measured image path available to
  the Windows host and independent containers.
- Its task output is task-aggregate oriented and omits the per-execution
  attempt identifiers and actual dispatch/start/result timestamps required by
  the audit.
- It initializes recovery rows but does not populate them from actual recovery
  events.
- It converts missing measured accuracy to `0.0`, which would turn missing
  evidence into a fabricated value.
- Its fault scenarios have not been validated as publication-grade controlled
  conditions. The separate smoke validator is the validated smaller pipeline,
  not proof that this legacy full runner is ready.

These are readiness blockers, not passing tests. Keep the 600-run matrix
unstarted until the selected full-run pipeline uses the labelled image,
persists actual attempts and correlated recovery events, preserves missing
values as missing, and passes a matched multi-seed validation.

## SPSS preparation

**Conversion command used** (from the repository root):

```powershell
& '.\.venv\Scripts\python.exe' analysis\SPSS\convert_to_wide.py `
  edge-ai-orchestrator\experiments\results\run_metrics_long.csv `
  analysis\SPSS\edge_ai_wide_format.csv
& '.\.venv\Scripts\python.exe' analysis\SPSS\convert_to_wide.py `
  edge-ai-orchestrator\experiments\results\smoke-validation\run_metrics_long.csv `
  analysis\SPSS\edge_ai_wide_format_smoke_seed42.csv
```

The converter rejects duplicate or incomplete algorithm blocks and mixed
seed/scenario pairs. The syntax in
[edge_ai_analysis.sps](../analysis/SPSS/edge_ai_analysis.sps) specifies
descriptive statistics, repeated-measures ANOVA, Mauchly's test output,
Greenhouse-Geisser correction output, Bonferroni comparisons, Friedman test,
boxplots, and mean error-bar charts with 95% confidence intervals.

The syntax has been inspected but not executed in IBM SPSS. No statistical
significance or inferential conclusion is reported.

## Other verification commands

| Command | Result | Evidence/notes |
|---|---|---|
| From `edge-ai-orchestrator`: `& '..\.venv\Scripts\python.exe' -m unittest tests.test_orchestrator -v` | **PASS**, 8 tests | Unit suite uses in-memory fixtures; live action results are separately evidenced in the recovery report. |
| From `edge-ai-orchestrator`: `& '..\.venv\Scripts\python.exe' -m compileall -q orchestrator edge_agents experiments` | **PASS** | Python syntax check. |
| From `edge-ai-orchestrator`: `& 'C:\Users\prathish\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe' compose config -q` | **PASS** | Compose configuration parsed; Docker emitted only an obsolete `version` attribute warning. |

