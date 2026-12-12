# Inference Benchmark Report

## Result

MobileNetV3-Small and ResNet18 were each run on the same labelled image in four
execution configurations. Each configuration performed 5 warm-ups followed by
100 measured inferences. Cold-start wall time and model-loading time were
recorded separately from warm inference measurements. CUDA was synchronized
around measured CUDA execution.

**Reproduction command (from `edge-ai-orchestrator`):**

```powershell
& '..\.venv\Scripts\python.exe' experiments\inference_benchmark.py `
  --runs 100 --warmup 5 --device auto `
  --docker-container edge-node-3-high `
  --output experiments\results\inference_benchmark.json
```

**Result:** all eight configurations completed 100 measured inferences and
reported 100/100 ground-truth matches for the single `Samoyed` image.

**Evidence:** [inference_benchmark.json](../edge-ai-orchestrator/experiments/results/inference_benchmark.json).
The image is
[samoyed.jpg](../edge-ai-orchestrator/experiments/test_images/samoyed.jpg),
SHA-256 `f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a`.

Environment recorded by the benchmark: Python 3.12.10, PyTorch 2.11.0+cu128,
CUDA available, NVIDIA GeForce RTX 3050 Laptop GPU.

## Cold-start and warm inference results

Times are milliseconds. Standard deviation is sample standard deviation.
Percentiles use linear interpolation as implemented by the benchmark.

| Configuration | Model | Cold wall | Cold model load | Warm mean | Median | SD | P95 | P99 | Correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Host CPU | MobileNetV3-Small | 2468.743 | 67.925 | 11.816 | 11.293 | 3.268 | 18.404 | 26.117 | 100/100 |
| Host CPU | ResNet18 | 319.385 | 243.284 | 25.753 | 24.998 | 3.761 | 30.203 | 38.284 | 100/100 |
| Host CUDA | MobileNetV3-Small | 702.923 | 260.834 | 12.510 | 11.834 | 3.250 | 19.434 | 20.597 | 100/100 |
| Host CUDA | ResNet18 | 352.524 | 218.702 | 22.212 | 24.895 | 5.060 | 26.561 | 26.822 | 100/100 |
| Docker CPU | MobileNetV3-Small | 3484.480 | 1382.573 | 11.540 | 7.149 | 9.418 | 33.213 | 37.409 | 100/100 |
| Docker CPU | ResNet18 | 1313.139 | 211.333 | 45.377 | 50.413 | 19.245 | 67.788 | 68.750 | 100/100 |
| Docker CUDA | MobileNetV3-Small | 2456.756 | 259.112 | 9.191 | 9.224 | 2.506 | 13.746 | 15.986 | 100/100 |
| Docker CUDA | ResNet18 | 1896.039 | 323.724 | 5.584 | 4.771 | 1.517 | 8.239 | 9.266 | 100/100 |

The cold wall measurement includes the first complete inference call. The
separately reported model-load value is the engine's model-loading measurement;
neither is mixed into the 100 warm samples.

## GPU memory

Allocated/peak CUDA memory during the warm measurement window, in MiB. CPU
configurations have no CUDA allocation.

| Configuration | Model | Allocated | Peak |
|---|---|---:|---:|
| Host CUDA | MobileNetV3-Small | 18.93 | 21.42 |
| Host CUDA | ResNet18 | 53.91 | 64.18 |
| Docker CUDA | MobileNetV3-Small | 17.93 | 20.42 |
| Docker CUDA | ResNet18 | 52.81 | 63.09 |

## Docker CPU and RAM sampling

The benchmark used `docker stats --no-stream` while inference was running in
`edge-node-3-high`. CPU percentages can exceed 100% because the container can
use multiple cores. RAM values are sampled usage ranges, not per-inference
peaks.

| Configuration/model | Samples | CPU range | RAM range |
|---|---:|---:|---:|
| Docker CPU / MobileNetV3-Small | 6 | 0.08–399.05% | 943.3–1286.1 MiB |
| Docker CUDA / MobileNetV3-Small | 5 | 2.65–334.73% | 975.6–1727.5 MiB |
| Docker CPU / ResNet18 | 6 | 165.10–397.37% | 1261.6–1403.9 MiB |
| Docker CUDA / ResNet18 | 4 | 47.31–392.40% | 1040.4–1801.2 MiB |

## Interpretation and limitations

- Accuracy is calculated from the model's predicted label compared with the
  supplied ground-truth label, not from confidence scores.
- Repeating one image 100 times measures timing repeatability and single-image
  agreement only. **It is not a representative model-accuracy evaluation.**
- Docker CPU/RAM samples are sparse container snapshots; no energy or GPU
  utilization measurement was recorded.
- These values describe this machine, software stack, image, and run. They do
  not establish general performance or statistical significance.
