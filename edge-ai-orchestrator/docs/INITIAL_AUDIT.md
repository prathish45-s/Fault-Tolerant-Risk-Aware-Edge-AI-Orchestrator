# Initial Repository Audit (verified 2026-12-12)

## Repository structure

The repository contains an existing FastAPI/Python orchestrator and an existing React/TypeScript dashboard. It also includes a Streamlit dashboard, Docker configuration, edge-agent, model registry, risk, scheduling, recovery, SQLite, and benchmark modules.

## Existing implementation

The repository contains persistent Uvicorn, node-agent, and Streamlit processes in
Compose, plus a React application and a Python API with registration, heartbeat,
task dispatch, completion, and failure endpoints. The Python inference code already
attempts real torchvision MobileNetV3-Small and ResNet18 inference and fails when
weights or inputs are unavailable. These paths require verification in the target
environment; their presence does not establish that Docker, weights, or dataset
access work.

## Verified gaps

1. **Initial state was seeded with fictional edge nodes** before live agents registered; these values could mask absent containers.
2. **Agent failures could terminate the process** rather than report failure and continue. Retry state also needed explicit rescheduling.
3. **Host memory was reported as container memory** when cgroups were unavailable. The collector now leaves per-container memory at unavailable/zero source values and labels that limitation; cgroup limits are read when present.
4. **Telemetry has limits.** GPU and temperature can be measured when their system interfaces exist; battery and some injected conditions are simulations. Network delay injection is application-level rather than `tc/netem`.
5. **The TypeScript module still contains an independent simulator.** The Node server's current mapped routes proxy to Python first, but stale duplicate routes and simulator code remain in the repository and need full removal/cleanup.
6. **The benchmark path still simulates load, failure probability, latency and energy.** Its output is unsuitable as measured experiment data. The experiment framework must not be treated as a completed reproducible real-inference study.
7. **The CSV/SPSS artifacts exist, but include prior generated rows.** They have not been verified as measured data and are preserved without being represented as valid experimental results.
8. **The inference path uses pretrained torchvision weights** and real image bytes/path, but dispatch, input upload, labels, measured validation accuracy, and execution path require end-to-end validation. Reported registry accuracy is not a measurement on the project's evaluation split.
9. **Risk ML is not trained by default.** The current risk module contains remnants of hand-assigned heuristic weights; it must not be described as a validated predictor.

## Scope note

This audit is a verified inventory, not a claim that all acceptance criteria are met.
Compose limits are local Compose `cpus` and `mem_limit`; nodes are containers on one
host, not physically heterogeneous devices. Existing result databases and CSVs were
not replaced because they may be user data.

## Changes begun in this pass

- Removed fabricated pre-registration nodes from FastAPI initialization.
- Added container memory-limit detection and prevented host-wide RAM from being labelled as container RAM.
- Made agent-side inference exceptions report to the orchestrator so the persistent agent loop continues.
- Added base64 image forwarding to the real inference engine task input.
- Rescheduled retryable failures using a fresh orchestrator decision.

These changes are a partial remediation. Existing synthetic benchmark logic, duplicate
TypeScript simulation code, experiment design gaps, and environment-dependent model
execution remain. See the repository documentation for reproduction boundaries.
