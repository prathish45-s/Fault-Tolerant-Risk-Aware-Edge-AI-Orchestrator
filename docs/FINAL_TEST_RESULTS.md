# Final Test Results

**Date:** 2026-12-12. Only tests actually executed are marked `PASS`. The full 600-run experiment was not launched.

## Commands and outcomes

| Component | Command/check | Result | Status | Evidence |
|---|---|---|---|---|
| Python environment | `.venv\Scripts\python.exe --version` | Python 3.12.10 | PASS | Local command output |
| PyTorch/CUDA | `.venv\Scripts\python.exe -c "import torch; ..."` | PyTorch 2.11.0+cu128; CUDA true; RTX 3050 Laptop GPU | PASS | Local command output |
| CUDA operation | 4x4 CUDA matrix multiply; synchronize and memory query | `cuda:0`, shape 4x4, sum 3680, allocated 8,520,704 bytes. After both model inferences, PyTorch reported 9,568,256 allocated bytes; `nvidia-smi` showed 355 MiB host GPU memory used during dataset evaluation. | PASS | Local command output |
| Python tests | `..\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --ignore=datasets` from `edge-ai-orchestrator` | 15 passed, 4 FastAPI `on_event` deprecation warnings | PASS | Test output in audit session |
| Frontend production build | `npm.cmd run build` | Vite production build succeeded | PASS | `dist/` |
| TypeScript | `npm.cmd run lint` | `tsc --noEmit` succeeded | PASS | Command output |
| Frontend tests | `npm.cmd test` with local process identity access | 6 passed, 0 failed | PASS | Command output |
| Compose config | `docker compose config --quiet` | Valid, no warnings after repair | PASS | `edge-ai-orchestrator/docker-compose.yml` |
| Compose services | `docker compose up -d --no-build`; `docker compose ps` | Six containers running; orchestrator healthy | PASS | Docker Engine output |
| API and agents | `/health`, `/state`, `/events` | API healthy; three edge nodes registered/available, cgroup telemetry | PASS | Live API and suite JSON |
| Container resources | `docker stats --no-stream`; `docker inspect` | Low 1 CPU/2 GiB, medium 2 CPU/4 GiB, high 4 CPU/8 GiB, cloud 4 CPU/8 GiB | PASS | Docker Engine output |
| CPU inference | Direct engine invocation, sample `samoyed.jpg`, both checkpoints | MobileNet 186.776 ms; ResNet18 68.522 ms; both predicted Samoyed | PASS | `experiments/results/final_validation/` audit command output |
| CUDA inference | Direct engine invocation, sample `samoyed.jpg`, both checkpoints | MobileNet 1,229.581 ms; ResNet18 211.913 ms; both predicted Samoyed. Cold-load timings include loading and are not comparable with warm-only latency. | PASS | Same as above |
| Dataset integrity | Manifests, IDs, paths, class counts, fresh predictions | Split counts 2,944/736/3,669; 37 classes; no ID overlap; all paths resolved; predictions/hashes match prior full evaluation | PASS | `experiments/results/final_validation/dataset_integrity_validation.json` |
| Dataset Top-1 | Fresh CUDA pass over official test manifest | 3,669/model; MobileNet 84.0011%; ResNet18 89.0706% | PASS | `experiments/results/final_validation/dataset_test_accuracy.json` |
| Dataset Top-5 and macro metrics | Reconcile preserved full-evaluator report with fresh Top-1/predictions | Existing Top-5 and macro figures agree with retained report; not recomputed by the fresh Top-1-only evaluator | PARTIAL | `experiments/results/dataset_evaluation/evaluation_report.json`, `dataset_integrity_validation.json` |
| KEEP/MIGRATE/SWITCH_MODEL/REPLICATE/CLOUD_FALLBACK | Live Docker recovery suite, rerun after registry fix | All five passed; replication yielded one accepted and one suppressed attempt; migration target returned valid result | PASS | `experiments/results/final_validation/live-recovery-post-fix/` |
| Live recovery command | `..\.venv\Scripts\python.exe experiments\live_recovery_validation.py --results-dir experiments\results\final_validation\live-recovery-post-fix` from `edge-ai-orchestrator` | KEEP, SWITCH_MODEL, REPLICATE, CLOUD_FALLBACK, MIGRATE all true; fault-to-valid-result migration time 14,172 ms | PASS | Suite JSON in `live-recovery-post-fix/` |
| Matched scheduler smoke | For seeds 2026–2030: `..\.venv\Scripts\python.exe experiments\validated_smoke_matrix.py --scenario S1 --seed <seed> --output-dir experiments\results\final_validation\seed-<seed>` | 20/20 completed; all attempts actual; five paired blocks; seeded algorithm order | PASS | `experiments/results/final_validation/run_metrics_long.csv`, `task_events.csv`, `integrity_validation.json` |
| Recovery CSV | S1 smoke plus live recovery artifacts | S1 recovery CSV is header-only because no fault was injected; live recovery events are separate in `live-recovery-post-fix/` | PASS | `experiments/results/final_validation/recovery_events.csv` and live-recovery folder |
| SPSS wide conversion | `convert_to_wide.py` on clean run metrics | 5 rows, 23 columns, four algorithms, empty recovery fields preserved | PASS | `experiments/results/final_validation/edge_ai_wide_format.csv` |
| SPSS syntax review | Programmatic checks for repeated measures, sphericity, corrections, alternatives, plots | Required commands/guidance present | PASS | `analysis/SPSS/edge_ai_analysis.sps` |
| SPSS execution | Local executable lookup | No IBM SPSS executable found | NOT RUN | Local executable lookup |
| Streamlit HTTP | `Invoke-WebRequest http://127.0.0.1:8501/ -UseBasicParsing` | HTTP 200 | PASS | Live local service |
| React API proxy | Temporary production Node server; GET state; submit/poll labeled image task through `/api/orchestrator/tasks/submit` | Three registered nodes returned; actual inference task completed and accepted on edge-node-2 | PASS | Live HTTP check; server stopped afterward |
| Benchmark Lab | Production React server → Node proxy → FastAPI `/benchmark`, `numTasks=1` | Four real tasks (one per algorithm) completed. CSVs contain four runs/four tasks. Latency and throughput measured; CPU/RAM/energy and inapplicable recovery time returned null. | PASS | `experiments/results/final_validation/benchmark-lab/` |
| React navigation/browser integration | Browser clicks and visual loading/error-state flows | Not executed; build/type check, six Node tests, and live API proxy passed | NOT RUN | No browser E2E evidence |
| Full fault campaign | CPU/RAM/network degradation at controlled active-inference timestamps | Only abrupt Docker stop timing was fully exercised in the live recovery suite | PARTIAL | Live recovery JSON; see remaining issues |

## Clean validation outputs

- `experiments/results/final_validation/run_metrics_long.csv`
- `experiments/results/final_validation/task_events.csv`
- `experiments/results/final_validation/recovery_events.csv`
- `experiments/results/final_validation/edge_ai_wide_format.csv`
- `experiments/results/final_validation/integrity_validation.json`
- `experiments/results/final_validation/dataset_test_accuracy.json`
- `experiments/results/final_validation/dataset_integrity_validation.json`
- `experiments/results/final_validation/historical_csv_audit.json`
- `experiments/results/final_validation/live-recovery-post-fix/`
- `experiments/results/final_validation/benchmark-lab/`

Historical experiment files were not overwritten or merged. The preserved legacy run-metrics CSV has 20 rows, the adjacent task CSV has 62 rows spanning 50 run IDs, and the recovery CSV has 8 rows spanning 6 run IDs. Treat them as incompatible historical evidence until their join relationships are separately audited. Live recovery and Benchmark Lab records remain in separate folders.
