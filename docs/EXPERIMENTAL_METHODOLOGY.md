# Experimental Methodology

The experiment framework uses scenario IDs S1-S5 and four scheduling algorithms. Smoke mode uses 3 seeds; full mode uses 30 seeds per scenario. Matched seed/scenario blocks randomize algorithm execution order and use the same task count and seed.

Run the framework:

```bash
cd edge-ai-orchestrator
python experiments/experiment_framework.py --mode smoke --tasks 50
python experiments/experiment_framework.py --mode full --tasks 50
```

Actual neural-network runs require a local image path or image bytes. Missing weights, dependencies, hardware, or data produce explicit failures and missing measurements rather than fabricated values.

## Dataset-level top-1 accuracy

The repeated-image inference benchmark measures latency repeatability and
single-image agreement; it is not a dataset accuracy estimate. For dataset
evaluation, prepare a UTF-8 CSV manifest with these columns:

```csv
sample_id,image_path,ground_truth_label
validation-0001,images/validation-0001.jpg,Samoyed
validation-0002,images/validation-0002.jpg,tabby
```

Relative image paths are resolved from the manifest directory. Labels must match
the pretrained model's output category names (comparison is case-insensitive).
Use a fixed held-out dataset and the same manifest for every model and device.
Record the dataset source, split, label mapping, and any exclusions alongside
the report; the manifest hash and each image hash are included in the output.
The evaluator reports per-sample predictions and top-1 accuracy for actual
neural-network inference. It does not infer a dataset from
`datasets/evaluation_dataset.json`, which currently contains benchmark metadata
but no labeled image paths.

Run from `edge-ai-orchestrator`:

```powershell
python experiments\dataset_accuracy.py `
  --manifest datasets\validation_manifest.csv `
  --models mobilenet_v3_small resnet18 `
  --device cpu `
  --dataset-source "Dataset citation or source URI" `
  --split validation `
  --exclusion-notes none `
  --output experiments\results\dataset_accuracy.json
```

Choose `--device cuda` only when CUDA is available. The same manifest and
labels should be used for each algorithm/run block when accuracy is compared
as an outcome.
