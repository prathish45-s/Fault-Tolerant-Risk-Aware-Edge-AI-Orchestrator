# Local Machine Validation

Validation date: 2026-12-12

| Component | Test performed | Actual result | Status |
|---|---|---|---|
| Operating system | Windows and PowerShell diagnostics | Windows NT 10.0.26300.0, hostname DESKTOP-31N3DFL, PowerShell 5.1 | Pass |
| Python environment | Installed interpreter and virtual environment | Python 3.12.10 installed; project `.venv` created | Pass |
| Python package environment | pip install of ML and API dependencies | PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 installed | Pass |
| NVIDIA host GPU | `nvidia-smi` | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, driver WDDM | Pass |
| PyTorch CUDA | Host tensor matmul | CUDA 12.8 available; one device; `torch.Size([1024, 1024])` on `cuda:0` | Pass |
| Docker engine | Docker Desktop start and `docker info` | Docker Desktop 4.102.0; Linux engine 29.10.1 | Pass |
| Docker CLI | `hello-world` | Docker image pulled and Hello World returned | Pass |
| Docker Compose | `docker compose version` and `docker compose config` | Compose v5.8.1; configuration parsed | Pass |
| Docker GPU | NVIDIA CUDA sample container | RTX 3050 visible; nbody CUDA benchmark returned 1960.102 GFLOP/s | Pass |
| Docker build | `docker compose build` | All orchestrator, agent, cloud, and dashboard images built | Pass |
| Docker startup | `docker compose up -d` | Orchestrator healthy and all containers started | Pass |
| Edge agents | Registration and heartbeat | edge-node-1, edge-node-2, edge-node-3, and cloud-worker-1 registered | Pass |
| Resource monitoring | `/state` container telemetry | Cgroup CPU/RAM and measured HTTP latency returned | Pass |
| Real MobileNet inference | CUDA pretrained MobileNetV3-Small test | Predicted `Samoyed`, confidence `0.757887`, inference `923.238 ms` initially cold on host CUDA | Pass |
| Real ResNet inference | CUDA pretrained ResNet18 test | Predicted `Samoyed`, confidence `0.884676`, inference `156.091 ms` after host warm-up | Pass |
| Real Docker task execution | Submit task to orchestrator | ResNet18 task completed on edge-node-3 through the Docker agent | Pass |
| Docker GPU visibility | `docker exec edge-node-3-high nvidia-smi` | RTX 3050 visible inside edge-node-3-high | Pass |
| MIGRATE | Live task reassignment after node failure | Cloud/edge task migrated and completed on edge-node-3; real result returned | Pass |
| KEEP | Unit and live scheduling test | Initial placement produced KEEP for healthy edge nodes | Pass |
| SWITCH_MODEL | Unit test | Test suite passed; Docker live demonstration not separately executed | Conditional |
| REPLICATE | Unit test and duplicate-suppression test | Duplicate completion protection passed | Conditional |
| CLOUD_FALLBACK | Unit test and live container availability | Cloud fallback implementation remains available; live forced fallback not separately executed | Conditional |
| Scheduling baselines | Python/TypeScript unit tests | Four scheduling implementations and existing tests checked | Conditional |
| Experiment logging | Smoke experiment framework | Smoke framework executed; synthetic benchmark remains subject to implementation limitations | Conditional |
| Real smoke experiment | 20 live algorithm/scenario runs | 20 run-level rows and 20 task-level rows generated; 0 recovery rows (no recovery occurred) | Pass |
| SPSS preparation | Wide-format conversion script | Script and syntax generated; no statistical significance claimed | Conditional |
| Frontend build | `npm run build` | Vite production build passed | Pass |
| Frontend tests | `npm test` | 6 TypeScript tests passed | Pass |
| Python tests | `pytest edge-ai-orchestrator/tests -q` | 8 tests passed | Pass |

## Executed evidence

Host CUDA tensor operation:

```text
PyTorch: 2.11.0+cu128
CUDA available: True
CUDA version: 12.8
Device count: 1
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
Tensor operation passed: torch.Size([1024, 1024]) cuda:0
```

Docker GPU sample:

```text
GPU Device 0: "Ampere" with compute capability 8.6
16384 bodies, total time for 10 iterations: 27.390 ms
1960.102 single-precision GFLOP/s
```

Live Docker task:

```text
status: COMPLETED
assignedNodeId: edge-node-3
modelId: resnet18
predictedLabel: Samoyed
confidenceScore: 0.884678
executionTimeMs: 23.022
measuredAccuracyPct: 100.0
slaViolated: false
```

The live migration occurred from an unavailable source node to edge-node-3. It is task reassignment and re-execution, not live container checkpoint migration.
