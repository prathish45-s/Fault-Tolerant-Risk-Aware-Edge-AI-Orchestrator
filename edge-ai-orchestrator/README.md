# Edge AI orchestrator prototype

This repository contains a FastAPI service, persistent Docker agents, a React
dashboard at the repository root, a Streamlit view, and research scaffolding. It is
not yet a validated experimental system. Containers share the Docker host and do
not represent physically heterogeneous devices.

## Start services

```powershell
cd edge-ai-orchestrator
docker compose up --build
```

The API is on `http://localhost:8000`, Streamlit on `http://localhost:8501`, and
the React dashboard can be started from the repository root with `npm run dev`.
The Node server proxies its orchestrator API calls to `PYTHON_ORCHESTRATOR_URL`
(default `http://127.0.0.1:8000`).

Agents register and heartbeat with the API. Resource measurements use cgroups when
available. When cgroup memory is unavailable, per-container memory is not available;
host-wide RAM is not substituted. GPU is detected using `nvidia-smi` when present.
Temperature and battery fields indicate whether they came from a sensor or are
simulated. Network latency is a measured HTTP health-request round trip when the API
is reachable; injected delay is application-level.

## Real inference

The inference engine supports torchvision MobileNetV3-Small and ResNet18 with
pretrained ImageNet weights. It requires PyTorch, torchvision, Pillow, downloadable
or cached weights, and an actual image supplied as `image_path` or `image_base64`.
Use `/tasks/submit` with `image_base64`, a ground-truth label when available, model,
deadline, accuracy requirement, and algorithm. The node reports the actual predicted
class, confidence, model load time and inference duration. Ground-truth comparison
only evaluates the supplied label; it is not a dataset-level accuracy estimate.

## Current research limitations

- `/benchmark` runs a bounded real-inference S1 smoke benchmark for 1–50 tasks per
  scheduler. It does not inject faults; CPU/RAM/energy values are returned as
  unavailable when not measured. CSV evidence is saved under
  `experiments/results/final_validation/benchmark-lab/`.
- `experiments/experiment_framework.py` remains a separate broader scenario runner.
  Its application-level fault injections and task input paths require validation
  before using its output as research evidence.
- Existing CSV and SQLite result artifacts are preserved and must not be assumed to
  contain measured observations without provenance verification.
- The ML risk predictor is not trained by default. Rule-based scores are heuristics.
- Fault injection endpoints primarily alter application telemetry; they do not
  enact cgroup stress, Docker stop/restart, or `tc/netem` network shaping.
- Task reassignment reruns inference from original input; it is not live container
  migration. Exactly-once completion is guarded in the in-memory task manager, not a
  distributed transaction across process crashes.
- Oxford-IIIT Pet split integrity, held-out dataset metrics, and one live Docker
  recovery suite are validated for seed 42; they are not a multi-seed study.
- The 30-seed matched experiment matrix and SPSS inferential pipeline remain
  unvalidated end-to-end. No 600-run experiment or significance claim is included.

See [docs/INITIAL_AUDIT.md](docs/INITIAL_AUDIT.md) and the root `docs/` files for
architecture, methodology, reproducibility, measurement limitations, interpretation,
and API notes. See [the dataset accuracy report](../docs/DATASET_ACCURACY_EVALUATION.md)
for measured Oxford-IIIT Pet results and evidence. The exact Compose smoke checks and
test availability depend on local Docker, Python packages, model-weight access, and
image data.
