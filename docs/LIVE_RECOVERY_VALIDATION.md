# Live Recovery Validation

## Result

The final live Docker suite passed all five recovery actions. It executed actual
image-classification inference in the edge-agent and cloud-worker containers.
The suite did not use simulated inference results.

**Command run (from the repository root):**

```powershell
Set-Location edge-ai-orchestrator
& '..\.venv\Scripts\python.exe' experiments\live_recovery_validation.py
```

**Result:** exit code 0; suite `live-20261212T081959Z`; KEEP, SWITCH_MODEL,
REPLICATE, CLOUD_FALLBACK, and MIGRATE all passed.

**Evidence:** [live-20261212T081959Z.json](../edge-ai-orchestrator/experiments/results/live-20261212T081959Z.json),
[task_events.csv](../edge-ai-orchestrator/experiments/results/task_events.csv),
and [recovery_events.csv](../edge-ai-orchestrator/experiments/results/recovery_events.csv).

## Action results

| Action | Result | Live evidence |
|---|---|---|
| KEEP | **PASS** | Task `live-20261212T081959Z-keep-5a1e5c2e` completed on edge-node-2 (CPU), MobileNetV3-Small, actual inference 68.131 ms. Ground-truth label `Samoyed` matched; the 10,000 ms deadline was met. |
| SWITCH_MODEL | **PASS** | Task `live-20261212T081959Z-switch-model-0e9f603f`: ResNet18 was replaced by MobileNetV3-Small on edge-node-3 (CUDA). The decision recorded ResNet18 expected latency 32.5 ms > 25 ms deadline; MobileNetV3-Small expected latency 12 ms and profile accuracy 67.4% >= 65% minimum. Actual inference was 22.083 ms, the returned label matched `Samoyed`, and the SLA was met. |
| REPLICATE | **PASS** | Task `live-20261212T081959Z-replicate-24d82455` had two unique execution attempts and two actual ResNet18 inferences. edge-node-3/CUDA completed in 38.819 ms and was accepted. edge-node-1/CPU completed in 497.684 ms and was rejected as `DUPLICATE_SUPPRESSED`; the logical task completed once. |
| CLOUD_FALLBACK | **PASS** | Task `live-20261212T081959Z-cloud-fallback-254ff34d` was dispatched to independent Docker service `cloud-worker-1` after all edge nodes were unavailable. MobileNetV3-Small CPU inference took 79.081 ms; measured network latency was 2.607 ms and API task wall time was 1,284.659 ms. The returned label matched `Samoyed`. |
| MIGRATE | **PASS** | Task `live-20261212T081959Z-migrate-4b48776a` was running on edge-node-1 when its actual container was stopped. After heartbeat-timeout detection, the task was reassigned to edge-node-3 and re-executed from the original input. The CUDA ResNet18 result took 782.833 ms and was accepted. See the recovery timeline below. |

### SWITCH_MODEL timestamps and dashboard

The switch decision was recorded at `2026-12-12T08:20:02.410Z`; dispatch was
`08:20:02.757Z`, execution started at `08:20:02.774Z`, and the valid result
arrived at `08:20:02.840Z`. The decision includes the original and selected
model IDs, source and destination node, rationale, and task ID in the JSON
evidence. The result is a single-image ground-truth check, not a dataset
accuracy estimate.

The dashboard action was visually checked in
[dashboard-switch-model.png](../edge-ai-orchestrator/experiments/results/dashboard-switch-model.png).
That screenshot is from an earlier successful switch run; the final run's
decision and task values are in the JSON evidence above.

### REPLICATE resource overhead

Docker CPU and RAM snapshots bracketed execution:

| Container | Before | After |
|---|---|---|
| edge-node-1-low (CPU replica) | 0.78% CPU; 385.1 MiB RAM | 0.00% CPU; 450.5 MiB RAM |
| edge-node-3-high (CUDA replica) | 3.08% CPU; 856.4 MiB RAM | 3.05% CPU; 855.8 MiB RAM |

The additional completed inference consumed 497.684 ms of measured execution
time on edge-node-1. These are point-in-time container snapshots, not peak
resource measurements. Per-attempt GPU memory and energy are not exposed by the
task result API.

### MIGRATE recovery timeline

| Event | UTC |
|---|---|
| Fault/container stop | 2026-12-12 08:20:44.967 |
| Heartbeat-timeout detection | 2026-12-12 08:20:52.524 |
| Recovery decision | 2026-12-12 08:20:52.524 |
| Destination execution started | 2026-12-12 08:20:53.374 |
| First valid result | 2026-12-12 08:20:59.170 |

Fault-to-detection was 7.557 seconds; fault-to-valid-result recovery time was
14.203 seconds. The source attempt was interrupted by the stopped container;
the destination ran a new inference and returned the accepted result. This is
**task reassignment and re-execution, not live container checkpoint migration**.

## Unit and Docker integration coverage

**Unit-test command:**

```powershell
Set-Location edge-ai-orchestrator
& '..\.venv\Scripts\python.exe' -m unittest tests.test_orchestrator -v
```

**Result:** 8 tests passed. These use deterministic in-memory fixtures; they are
not substitutes for the live Docker suite.

| Action | Unit-test coverage | Docker integration | Real inference |
|---|---|---|---|
| KEEP | PASS — healthy-node assignment | PASS | PASS |
| MIGRATE | PASS — node-stop recovery/reassignment | PASS — actual container stop and heartbeat timeout | PASS |
| SWITCH_MODEL | PASS — deadline/model-switch decision | PASS | PASS |
| REPLICATE | PASS — duplicate-completion protection | PASS — two independent agents and duplicate suppression | PASS on both attempts |
| CLOUD_FALLBACK | PASS — fallback decision (unit test is simulated) | PASS — independent cloud-worker container | PASS |

## Failed preliminary condition

A preliminary SWITCH_MODEL condition on edge-node-2 used a 94.9 ms deadline.
The actual MobileNetV3-Small inference took 114.316 ms and violated that
deadline; that attempt was **not** counted as a pass. The final controlled test
uses the measured high-tier profile on edge-node-3 and a 25 ms deadline, then
checks the actual CUDA inference against that deadline. The final task measured
22.083 ms and passed.

## Remaining limitations

- The classification input is one labelled Samoyed image. Its correct label
  establishes only a single-sample match.
- Replication overhead is represented by execution time and before/after
  container CPU/RAM snapshots; energy and per-attempt GPU-memory cost were not
  measured.
- The final action-validation suite is functional evidence, not a matched
  algorithm experiment and does not add run-level rows to
  `run_metrics_long.csv`.
