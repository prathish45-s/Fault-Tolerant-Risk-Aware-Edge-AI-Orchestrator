# API Documentation

- `GET /health`: health and SQLite record counts
- `GET /state`: nodes, tasks, and decisions
- `POST /agents/register`: edge-agent registration
- `POST /agents/heartbeat`: heartbeat and assigned-task polling
- `POST /tasks/submit`: submit and schedule a task
- `POST /tasks/result`: submit an inference result
- `POST /tasks/failure`: report an execution failure
- `POST /fault`: inject an application-level fault
- `POST /restart-node`: restore availability
- `POST /node-resources`: update an injected telemetry value
- `POST /benchmark`: run a bounded, actual-inference normal-operation smoke check.
  Request body: `{"numTasks": 1}` (1–50 tasks per scheduler). Runs all four
  schedulers against the fixed validation image and returns measured completion,
  SLA, end-to-end latency, and throughput metrics. CPU/RAM, energy, and recovery
  measurements are `null` when unavailable. Evidence is written to a unique folder
  under `experiments/results/final_validation/benchmark-lab/`.
- `POST /recovery/sweep`: run heartbeat and timeout recovery sweep
