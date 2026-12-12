# Final Project Audit

**Audit date:** 2026-12-12  
**Scope:** Independent inspection and execution against the current repository, local Windows environment, running Docker Desktop stack, and RTX 3050 Laptop GPU.  
**Result:** The core service, actual inference, all five recovery actions, and a 20-task matched smoke run passed. The repository is **not fully validated for publication**; remaining experiment, risk-model, telemetry, and dashboard limits are listed below.

## Environment and service evidence

- Project interpreter: `.venv\Scripts\python.exe`, Python 3.12.10, PyTorch 2.11.0+cu128; CUDA available on NVIDIA GeForce RTX 3050 Laptop GPU.
- Host CUDA matrix operation completed on `cuda:0`; measured allocated GPU memory was 8,520,704 bytes for the operation. After loading and running both checkpointed models, PyTorch reported 9,568,256 allocated bytes.
- `nvidia-smi` reported a 4,096 MiB device. The host showed 183 MiB used before inference; utilization reached 25% and 355 MiB used during the full dataset evaluation.
- Docker Desktop 4.102.0, Engine 29.10.1, and Compose 5.8.1 were available after local Docker access was granted. WSL 2 is running with `docker-desktop` as the default distribution; Ubuntu is installed but stopped.
- `docker compose config --quiet` passed. `docker compose up -d --no-build` left all six configured containers running; the orchestrator was healthy. All three edge agents registered and reported available telemetry from `container_cgroup`.
- `docker stats` and inspect confirmed individual limits: low 1 CPU/2 GiB, medium 2 CPU/4 GiB, high 4 CPU/8 GiB, and cloud worker 4 CPU/8 GiB. The high node had a GPU device request. These are containers on one host, not separate physical edge devices.
- FastAPI `/health` returned healthy; Streamlit returned HTTP 200. The React production bundle builds. A temporary production Node server proxied a real image task to the same Python FastAPI service; the task completed with an accepted actual neural-network result. Browser navigation and visual interaction were not exercised.

## Repairs made during this audit

1. Runtime model feasibility now reads validation Top-1 and Top-5 fields when they exist. Held-out test accuracy remains reporting-only. A regression test now deliberately gives validation and test different values and checks that selection uses validation.
2. The live recovery runner accepts `--results-dir`; recovery evidence is isolated under `experiments/results/final_validation/` instead of being appended to historical CSVs.
3. The smoke runner accepts a single `--scenario`, randomizes algorithm order deterministically per seed, and validates the selected paired blocks.
4. Smoke run records now include `recovery_success_rate_pct`; it stays empty when there were no recovery events. This fixes the long-to-wide SPSS conversion schema mismatch.
5. Removed Compose's obsolete `version` field. Compose configuration validation now runs without the prior warning.
6. Replaced the disabled 501 Benchmark Lab route with a bounded actual-inference S1 harness (1–50 tasks per algorithm), mounted its script/image/output path into the orchestrator, and changed unmeasured CPU/RAM/energy/recovery values to display as N/A.

## Component audit

| Component | Test | Actual result | Status |
|---|---|---|---|
| Docker infrastructure | Compose config, `up -d --no-build`, health | Six services running; orchestrator healthy | PASS |
| Edge agents | Registration, heartbeats, telemetry | Three agents available; per-container source is cgroup | PASS |
| Cloud worker | Actual fallback inference | Independent `cloud-worker-1` completed inference | PASS |
| Docker limits | Engine inspect and stats | Per-container CPU and RAM limits match Compose | PASS |
| CUDA | RTX detection and tensor operation | CUDA tensor operation passed on `cuda:0` | PASS |
| MobileNetV3-Small | Real sample inference on CPU and CUDA | Both predicted Samoyed; checkpoint SHA-256 verified | PASS |
| ResNet18 | Real sample inference on CPU and CUDA | Both predicted Samoyed; checkpoint SHA-256 verified | PASS |
| Oxford-IIIT Pet evaluation | Split integrity and fresh official-test inference | 2,944/736/3,669 disjoint rows, 37 classes; all 3,669 test predictions per model matched preserved image hashes, labels, and Top-1 predictions. Fresh Top-1: MobileNet 84.0011%, ResNet18 89.0706%. Top-5/macro values are from the preserved full evaluator report. | PARTIAL |
| Resource monitoring | Engine stats, API telemetry source | CPU/RAM cgroup telemetry verified; host GPU works. Per-attempt GPU, temperature, battery, and power are not all measured; some are simulated and labeled. | PARTIAL |
| Risk scoring | Controlled unit tests and source inspection | Rule-based risk scores are active. The RandomForest path refuses prediction unless trained; no separated training/evaluation set or model metrics exist. | PARTIAL |
| KEEP | Live Docker inference | Healthy edge agent returned accepted result | PASS |
| MIGRATE | Stop source container during task | Heartbeat timeout triggered reassignment; accepted result on edge-node-3. Latest fault-to-result recovery: 14,172 ms. | PASS |
| SWITCH_MODEL | Real model/deadline condition | Selected replacement model executed and returned valid result | PASS |
| REPLICATE | Two edge executions | Two real attempts; one result accepted, one duplicate suppressed | PASS |
| CLOUD_FALLBACK | Edge agents stopped | Independent cloud container returned actual CPU inference | PASS |
| Scheduling algorithms | Five matched S1 seeds, four algorithms | 20 real inference tasks completed; all four algorithms represented in each block | PARTIAL |
| Fault injection | Live abrupt container stop plus injected CPU/RAM/network paths | Abrupt stop during live task passed. CPU/RAM/network injection is application-level and was not independently verified under controlled active-load timing. | PARTIAL |
| Experiment records | Clean S1 CSV integrity validation | 20 unique run/task/attempt IDs; five complete paired blocks; 20 accepted actual inferences; failures retained; zero recoveries correctly represented as empty | PASS |
| Benchmark Lab | Production React route through Node proxy to `/benchmark`, one task per scheduler | Four actual inferences completed; measured latency/throughput returned; CPU/RAM/energy correctly returned null; four run and task rows saved separately | PASS |
| Reproducibility | Fixed image/deadline, five seeds, seeded order | Repeated clean smoke passed. Full scenario/seed/configuration matrix and hardware snapshots are incomplete. | PARTIAL |
| SPSS conversion | Long-to-wide conversion and structural checks | Five paired rows; four algorithms in order; missing recovery values preserved; syntax includes repeated measures, Mauchly, Greenhouse-Geisser guidance, Bonferroni, Friedman, plots | PASS |
| IBM SPSS execution | Local executable check | IBM SPSS is not installed; syntax execution and statistical output were not run | NOT RUN |
| React frontend | Production build, TypeScript check, Node tests, live API proxy task | Build and type check passed; six Node tests passed; proxy task and Benchmark Lab completed actual inference. Browser navigation and visual interaction were not exercised. | PARTIAL |
| Integration | Live recovery suite and smoke matrix | Five live actions and 20 actual S1 tasks passed. Other fault scenarios and frontend end-to-end behavior remain incomplete. | PARTIAL |

## Research interpretation

This audit establishes local functionality for the tested paths; it does not establish statistical superiority. The smoke matrix has one normal scenario, one fixed image, one task per algorithm per seed, and sequential execution against a shared host. It is not the complete controlled experiment. The 600-run experiment was not started.

The risk predictor must be described as rule-based in the current runnable configuration. Temperature/battery and some fault inputs are simulated; battery and power telemetry are not physical measurements on these containers. The dataset test metrics support the held-out split only and are not runtime model-selection criteria after the repair.

Evidence is in [FINAL_TEST_RESULTS.md](FINAL_TEST_RESULTS.md), [REMAINING_ISSUES.md](REMAINING_ISSUES.md), the [historical CSV audit](../edge-ai-orchestrator/experiments/results/final_validation/historical_csv_audit.json), and `../edge-ai-orchestrator/experiments/results/final_validation/`.
