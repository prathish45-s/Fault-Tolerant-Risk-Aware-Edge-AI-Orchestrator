# Research Improvement Report

**Overall status: PARTIAL** — the requested validation work is implemented and the live checks pass, but risk prediction has not been trained or evaluated and the controlled scheduler sample remains small.

## Work completed

| Area | Status | Evidence |
|---|---|---|
| Real CPU and memory pressure | PASS | [`os_fault_injection_validation.json`](../edge-ai-orchestrator/experiments/results/research_validation/os_fault_injection_validation.json) |
| Network delay and packet loss | PASS | Same report; Linux `tc netem` evidence and restored qdisc |
| Container-stop migration recovery | PASS | [`live-20261212T161021Z.json`](../edge-ai-orchestrator/experiments/results/research_validation/container_termination/live-20261212T161021Z.json) |
| Independent official test-set evaluation | PASS | [`dataset_metrics_independent.json`](../edge-ai-orchestrator/experiments/results/research_validation/dataset_metrics_independent.json) |
| Controlled scheduler smoke comparison | PASS, limited sample | [`paired_blocks_summary.json`](../edge-ai-orchestrator/experiments/results/research_validation/scheduler_restored_state/paired_blocks_summary.json) |
| React browser end-to-end smoke | PASS | [`frontend_e2e_report.json`](../edge-ai-orchestrator/experiments/results/research_validation/frontend_e2e_report.json) |
| Risk predictor | BLOCKED | [`risk_collector_schema_smoke_final.jsonl`](../edge-ai-orchestrator/experiments/results/research_validation/risk_collector_schema_smoke_final.jsonl) has four observations and no resolved labels |
| SPSS execution | NOT RUN | SPSS executable was not found; a CSV conversion is available |

## Measured outcomes

- CPU pressure reached 99.47% container CPU. The inference was accepted and overlapped the pressure interval.
- Touched memory increased from about 972 MiB to 1.198 GiB in the 2 GiB container. Accepted inference overlapped the pressure interval.
- Network shaping applied 250 ms egress delay with 50 ms variation and 3% configured random loss. The recorded qdisc showed dropped packets. Cleanup restored `noqueue`.
- A real container termination caused a successful `MIGRATE` from `edge-node-1` to `edge-node-3`; recovery took 15,574.96 ms.
- The official test split contains 3,669 images across 37 classes. MobileNetV3-Small scored 84.0011% top-1 and 98.9916% top-5, with macro F1 0.838186. ResNet18 scored 89.0706% top-1 and 99.4549% top-5, with macro F1 0.889037. Fresh predictions matched each checkpoint's preserved metrics and confusion matrix.
- Four paired scheduler smoke blocks were not used; the controlled sample is five seeded blocks, one inference per scheduler per block: 20/20 accepted actual inferences. All four policies had 100% completion and SLA success in this small normal-load sample. The proposed policy's mean end-to-end latency was 4,109.64 ms. These measurements do not establish statistical superiority.
- The browser smoke submitted and completed one real image task, verified it in the recovery log, ran one task for each of four benchmark policies (four actual inference attempts), and checked the controlled 503 error state.

## Implemented support

The OS harness uses container CPU/RAM pressure and Linux traffic control, with timestamped evidence and cleanup. The risk-data collector records live telemetry and future-outcome labels without substituting simulated temperature or battery values. The scheduler harness resets initial system state and records seeded order and state snapshots. The React test runs the built production bundle through the API proxy to avoid the stalled Vite development transform in this environment.

All new validation outputs are under `edge-ai-orchestrator/experiments/results/research_validation/`. Existing historical result folders were preserved.

## Validation commands

```powershell
..\.venv\Scripts\python.exe -m pytest tests -q
npm.cmd run lint
npm.cmd test
npm.cmd run test:e2e
```

Results: 15 Python tests passed; TypeScript lint passed; six frontend unit tests passed; one Playwright end-to-end test passed. See [Remaining Publication Gaps](REMAINING_PUBLICATION_GAPS.md) before treating this work as publication-ready.
