# Oxford-IIIT Pet Dataset Accuracy Evaluation

**Status:** Completed on 2026-12-12  
**Scope:** Dataset split, classifier-head training, held-out accuracy, CPU/CUDA latency, registry integration, and Docker recovery validation.  
**Research caution:** This is one seeded evaluation, not the planned 600-run experiment. It supports no statistical-significance or general performance-superiority claim.

## Dataset and usage terms

The official [Oxford-IIIT Pet Dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/) was reachable and its official image and annotation archives were downloaded and checksum-verified. The dataset includes 37 cat and dog breeds, including Samoyed. Its stated license is [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Attribute Parkhi et al., “Cats and Dogs,” CVPR 2012; original image owners retain their applicable image copyrights. Observe the license's attribution and ShareAlike requirements when distributing adapted material.

| Archive | Bytes | MD5 | SHA-256 |
|---|---:|---|---|
| `images.tar.gz` | 791,918,971 | `5c4f3ee8e5d25df40f4fd59a7f44e54c` | `67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d` |
| `annotations.tar.gz` | 19,173,078 | `95a8c909bbe2e81eed6a22bccdf3f68f` | `52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91` |

The official `trainval` membership was stratified into training and validation with seed 42. The official `test` membership was retained unchanged. All 7,349 images decoded successfully, all 37 class labels were consistent, and the train, validation, and test IDs had no overlap.

| Split | Images | Use |
|---|---:|---|
| Training | 2,944 | Classifier-head optimization only |
| Validation | 736 | Checkpoint selection and runtime accuracy/latency profiles |
| Official test | 3,669 | Final metrics only; excluded from training and selection |

Evidence: [dataset manifest](../edge-ai-orchestrator/experiments/results/dataset_evaluation/dataset_manifest.json), [train manifest](../edge-ai-orchestrator/experiments/results/dataset_evaluation/train_manifest.csv), [validation manifest](../edge-ai-orchestrator/experiments/results/dataset_evaluation/validation_manifest.csv), and [test manifest](../edge-ai-orchestrator/experiments/results/dataset_evaluation/test_manifest.csv).

## Model and training configuration

- Models: torchvision MobileNetV3-Small and ResNet18, initialized with their default pretrained ImageNet weights.
- Output heads: replaced with 37-class heads; the pretrained feature backbone was frozen and only the classifier head was fine-tuned.
- Optimizer: AdamW, learning rate `0.001`, weight decay `0.0001`.
- Seed: `42`; five epochs; batch size `16`; best checkpoint selected by validation top-1 accuracy, then validation loss.
- Training and validation transforms: training used random resized crop (224 px, scale 0.7–1.0), horizontal flip and mild color jitter; validation/test used resize to 256 px and center crop to 224 px. Both used ImageNet normalization.
- Hardware: Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128, CUDA 12.8, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM).
- Both models completed all five epochs on CUDA at batch size 16. No OOM fallback was needed. The evaluator implements batch-size reduction and CPU fallback, but that fallback path was not triggered in this run.

Command, run from `edge-ai-orchestrator`:

```powershell
& '..\.venv\Scripts\python.exe' experiments\oxford_pet_evaluation.py `
  --seed 42 --epochs 5 --batch-size 16 --validation-fraction 0.2 `
  --latency-samples 200 --warmup-samples 10 --device auto
```

The selected checkpoint for each model was epoch 4. All reported validation values below come from that selected checkpoint. The test set was evaluated once per model on the same 3,669 image IDs.

## Accuracy results

| Model | Validation Top-1 | Validation Top-5 | Test Top-1 | Test Top-5 | Macro precision | Macro recall | Macro F1 | Correct / incorrect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 86.82% | 99.05% | 84.00% | 98.99% | 85.33% | 83.81% | 83.82% | 3,082 / 587 |
| ResNet18 | 91.44% | 99.59% | 89.07% | 99.45% | 89.50% | 88.98% | 88.90% | 3,268 / 401 |

Each model evaluated 3,669 official test images. Per-class accuracy, precision, recall and F1 are recorded for all 37 breeds in [evaluation_report.json](../edge-ai-orchestrator/experiments/results/dataset_evaluation/evaluation_report.json); the class-level comparison is also available in the graph and confusion matrices below. Accuracy is calculated from ground-truth labels and predicted class IDs, not from confidence scores.

## Inference performance

Latency used 200 fixed, seed-selected validation images per model and execution device, batch size one, after 10 warm-up inferences. CUDA synchronization brackets each measured forward pass. Model loading and warm-up are reported separately from the warm forward-pass distribution. Timings are local-host measurements, not measurements on every deployment tier.

| Model | Device | Load (ms) | Warm-up (ms) | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Std dev (ms) | Peak GPU memory (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | CPU | 121.24 | 238.38 | 16.18 | 14.49 | 24.27 | 33.42 | 4.98 | N/A |
| MobileNetV3-Small | CUDA | 143.43 | 253.93 | 10.35 | 9.39 | 15.96 | 18.43 | 2.49 | 26.22 |
| ResNet18 | CPU | 197.98 | 313.51 | 39.87 | 31.06 | 73.62 | 100.61 | 18.49 | N/A |
| ResNet18 | CUDA | 908.41 | 332.73 | 9.58 | 8.57 | 17.27 | 26.93 | 4.93 | 70.97 |

CUDA peak allocated memory during the latency benchmark was 26.22 MB for MobileNetV3-Small and 70.97 MB for ResNet18; the corresponding end-of-run allocated values were 23.73 MB and 60.70 MB. CPU rows have no GPU-memory measurement. Model-load time is checkpoint/model/device initialization after the Python runtime has started; it is not full process startup time. Warm inference latency covers the model forward pass and excludes file decoding and image preprocessing.

## Runtime registry and checkpoint integration

The runtime registry now records both Oxford-IIIT Pet model profiles, including version, validation and test metrics, model size, per-device latency, hardware compatibility, checkpoint path and SHA-256. `top1_accuracy_pct`, the runtime feasibility field, is set from validation accuracy; test accuracy remains separate reporting metadata. The 37 breed names are stored as the model categories.

| Model | Version | Checkpoint size | SHA-256 |
|---|---|---:|---|
| MobileNetV3-Small | `oxford-iiit-pet-37-seed-42` | 6.059 MB | `f81218afb56699e28d3bbe08237e33f317ec767088500d71c55657f69c6eb8de` |
| ResNet18 | `oxford-iiit-pet-37-seed-42` | 42.783 MB | `5001d7ca77351d747ae5742b3040bfcf279dab0516d28dfd2e783833e5e40093` |

The inference engine verifies the configured checkpoint SHA-256 and uses the checkpoint's breed labels and preprocessing. If a task has no ground-truth label, per-request accuracy remains unknown (`null`); confidence is never treated as accuracy.

Docker Compose exposes the current source, registry, checkpoints and a persisted runtime SQLite database via bind mounts. Services were refreshed with `docker compose up -d --force-recreate --no-build`; no image rebuild was performed. The prior Docker SQLite database passed `PRAGMA integrity_check` before refresh and retained 41 task, 46 decision and 4 telemetry records.

## Docker recovery and dashboard validation

Command:

```powershell
& '..\.venv\Scripts\python.exe' experiments\live_recovery_validation.py `
  --api http://127.0.0.1:8000
```

The final suite `live-20261212T094131Z` passed all five actual Docker actions:

| Action | Result | Evidence |
|---|---|---|
| KEEP | PASS — actual MobileNetV3-Small inference on edge-node-2 | [live suite JSON](../edge-ai-orchestrator/experiments/results/live-20261212T094131Z.json), [task_events.csv](../edge-ai-orchestrator/experiments/results/task_events.csv) |
| SWITCH_MODEL | PASS — ResNet18 was replaced with MobileNetV3-Small on edge-node-2; actual CPU inference was 16.974 ms against an 848.776 ms task deadline. The attempt's checkpoint SHA matched the registry. Ground truth was omitted and per-request accuracy remained unknown. | [live suite JSON](../edge-ai-orchestrator/experiments/results/live-20261212T094131Z.json) |
| REPLICATE | PASS — two unique attempts executed actual ResNet18 inference independently: edge-node-1 CPU and edge-node-3 CUDA. One result was accepted; the other was duplicate-suppressed. | [live suite JSON](../edge-ai-orchestrator/experiments/results/live-20261212T094131Z.json), [task_events.csv](../edge-ai-orchestrator/experiments/results/task_events.csv) |
| CLOUD_FALLBACK | PASS — actual MobileNetV3-Small inference ran in the independent `cloud-worker-1` Docker container on CPU after edge agents were stopped. | [live suite JSON](../edge-ai-orchestrator/experiments/results/live-20261212T094131Z.json) |
| MIGRATE | PASS — heartbeat timeout after stopping edge-node-1 caused task reassignment and re-execution on edge-node-3; the valid accepted result came from that destination. This is task reassignment/re-execution, not live container checkpoint migration. Recovery time recorded: 14,619.8 ms. | [live suite JSON](../edge-ai-orchestrator/experiments/results/live-20261212T094131Z.json), [recovery_events.csv](../edge-ai-orchestrator/experiments/results/recovery_events.csv) |

The final live run produced seven task-attempt rows for five logical tasks and two recovery-event rows, one successful. The Streamlit dashboard returned HTTP 200, and its live decision table displayed the completed `SWITCH_MODEL` record with MobileNetV3-Small selected on edge-node-2. The dashboard was not replaced.

### Cold-start limitation and exploratory failures

The first high-tier CUDA switch attempt was not counted as a pass: model loading took 1,698.1 ms and the first CUDA forward took 1,651.4 ms against a 68.1 ms deadline; the worker also exceeded the heartbeat window while loading. A later high-tier attempt routed to cloud when measured network latency changed between profile sampling and dispatch. An intermediate migration-suite run also exposed an overstrict test assertion: the final task assignment changed after another recovery, although the recorded first migration destination had accepted the valid result. The assertion now checks the accepted attempt against the recorded migration target. The final controlled switch test therefore uses the medium-tier CPU profile and the preceding KEEP task to warm the same MobileNetV3-Small worker; it verifies a successful live model switch but does not establish that a cold CUDA switch meets tight deadlines. Warm CUDA model latency is benchmarked separately above.

## CSVs and graphs

The evaluation generated and audited:

- [dataset_accuracy_summary.csv](../edge-ai-orchestrator/experiments/results/dataset_accuracy_summary.csv)
- [per_image_predictions.csv](../edge-ai-orchestrator/experiments/results/per_image_predictions.csv) — 7,338 records (3,669 images × 2 models), including labels, confidence, correctness, latency, device and seed
- [model_latency_comparison.csv](../edge-ai-orchestrator/experiments/results/model_latency_comparison.csv) — four model/device configurations, 200 samples each
- [confusion_matrix_mobilenet.csv](../edge-ai-orchestrator/experiments/results/confusion_matrix_mobilenet.csv)
- [confusion_matrix_resnet.csv](../edge-ai-orchestrator/experiments/results/confusion_matrix_resnet.csv)
- [evaluation_report.json](../edge-ai-orchestrator/experiments/results/dataset_evaluation/evaluation_report.json) — full per-class metrics, training history, latency samples and integrity status

Graphs under `experiments/results/dataset_evaluation/graphs/`:

- [accuracy_top1_top5.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/accuracy_top1_top5.png)
- [per_class_accuracy.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/per_class_accuracy.png)
- [confusion_matrix_mobilenet_v3_small.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/confusion_matrix_mobilenet_v3_small.png)
- [confusion_matrix_resnet18.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/confusion_matrix_resnet18.png)
- [inference_latency_comparison.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/inference_latency_comparison.png)
- [latency_distribution_boxplots.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/latency_distribution_boxplots.png)
- [gpu_memory_comparison.png](../edge-ai-orchestrator/experiments/results/dataset_evaluation/graphs/gpu_memory_comparison.png)

The post-run CSV audit confirmed matching test image IDs for both models, correct per-image correctness flags, summary and confusion-matrix consistency, 37 confusion-matrix classes, nonnegative finite latency statistics, 200 samples per configuration, and actual CPU and CUDA rows.

## Verification commands and results

| Command/check | Result | Evidence |
|---|---|---|
| Dataset evaluator command above | PASS — both models trained/evaluated; report and outputs created | [evaluation_report.json](../edge-ai-orchestrator/experiments/results/dataset_evaluation/evaluation_report.json) |
| `validate_csv_exports(...)` post-run audit | PASS — 2 summary rows, 7,338 prediction rows, 4 latency configurations, 37 confusion classes, identical test IDs; CUDA measurements verified | `csv_integrity` in the evaluation report |
| `python -m unittest tests.test_oxford_pet_evaluation tests.test_dataset_accuracy tests.test_orchestrator -v` | PASS — 15 tests | Command executed from `edge-ai-orchestrator` |
| `python -m py_compile experiments\live_recovery_validation.py orchestrator\api\app.py experiments\oxford_pet_evaluation.py` | PASS | No syntax errors |
| `docker compose config -q` | PASS; Docker Compose emitted only the pre-existing obsolete `version` attribute warning | `docker-compose.yml` |
| `docker compose up -d --force-recreate --no-build` | PASS — six services healthy/running with source, registry, checkpoints and persisted DB mounted | Docker Compose output; `/health` returned healthy |
| Live Docker recovery command above | PASS — KEEP, SWITCH_MODEL, REPLICATE, CLOUD_FALLBACK and MIGRATE | [live suite JSON](../edge-ai-orchestrator/experiments/results/live-20261212T094131Z.json) |
| Dashboard browser check | PASS — HTTP 200; live switch row visible | Dashboard at `http://127.0.0.1:8501/`; decision also present in `/state` |

## Limitations and next work

- This is a single seed and five classifier-head epochs with frozen backbones. Repeat-seed training and broader hyperparameter work are not included.
- CPU/CUDA latency profiles are local-hardware measurements. They are not per-node calibration for every deployment class, and cold-start CUDA latency is not represented by warm P95.
- Per-request correctness cannot be known unless the task supplies a ground-truth label.
- No 600-run matched experiment matrix, SPSS inferential analysis, statistical-significance test, or performance-superiority claim was produced.
- The full planned experiment must remain gated on its separate scenario/CSV validation. No 600-run experiment was started.

The model checkpoints are local generated files and are excluded from source control. The dataset archive and split checksums, model checkpoint hashes, per-image predictions, and run metadata are retained in the evidence files linked above.
