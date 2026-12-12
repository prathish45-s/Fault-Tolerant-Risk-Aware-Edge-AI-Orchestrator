# Experiment Reproducibility

**Status: PASS** for environment capture and artifact generation. **SPSS execution: NOT RUN** because no SPSS executable was found on the host.

## Captured environment

[`experiment_reproducibility_manifest.json`](../edge-ai-orchestrator/experiments/results/research_validation/experiment_reproducibility_manifest.json) records the host, Python and Node versions, npm and package state, Docker client/server versions, Compose validation, image references, dependency snapshot, file hashes, checkpoint hashes, dataset manifest hash, scheduler run order, and SPSS executable lookup.

- Host: Windows 11; Python 3.12.10; Node 24.18.0; npm 12.2.1.
- Host Python reports PyTorch 2.11.0+cu128 and an NVIDIA GeForce RTX 3050 Laptop GPU. The independent dataset evaluation explicitly ran on CPU; do not infer GPU evaluation from host capability.
- Docker Engine client and server: 29.10.1; Docker Desktop 4.102.0; Compose config validation exit code 0.
- Docker images were rebuilt for the orchestrator and `edge-node-1`; the build status was captured as PASS.
- The official dataset split counts are train 2,944, validation 736, and test 3,669. Dataset, checkpoint, requirements, compose, source, package, and lockfile hashes are recorded in the manifest.

## Scheduler comparison

The controlled run used seeds 2031–2035, one S1 inference for each of four schedulers per seed, and a randomized scheduler order within each block. The harness reset the orchestrator and node services before each run and stored initial-state snapshots. The aggregate contains 20 runs and 20 accepted actual inferences. Recovery measures have no observations and remain blank/null; they were not converted to zero. The SPSS-ready conversion is [`edge_ai_wide_format.csv`](../edge-ai-orchestrator/experiments/results/research_validation/scheduler_restored_state/edge_ai_wide_format.csv). Conversion completed, but IBM SPSS was not executed.

## Reproduction commands

From `edge-ai-orchestrator/`:

```powershell
..\.venv\Scripts\python.exe experiments\os_fault_injection_validation.py --docker "C:\Users\prathish\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe"
..\.venv\Scripts\python.exe experiments\recompute_dataset_test_metrics.py
..\.venv\Scripts\python.exe experiments\collect_risk_training_data.py --help
```

The five-seed scheduler artifacts and risk collector smoke capture are preserved under `experiments/results/research_validation/`. The React E2E command is `npm.cmd run test:e2e` from the repository root; Playwright builds and serves the production bundle and submits only one task per benchmark policy.

Final regression results: Python `pytest` 15 passed; frontend lint passed; frontend unit tests 6 passed; Playwright E2E 1 passed. Dataset evaluation used the already trained checkpoints and did not retrain models.
