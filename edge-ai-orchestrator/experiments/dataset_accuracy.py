"""Evaluate pretrained image classifiers on a manifest of labeled images."""

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from edge_agents.inference.engine import EdgeInferenceEngine
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.task_manager.models import InferenceTask


MODELS = ("mobilenet_v3_small", "resnet18")
REQUIRED_COLUMNS = ("sample_id", "image_path", "ground_truth_label")


def load_manifest(manifest_path: str) -> List[Dict[str, str]]:
    """Load and validate a CSV manifest, resolving paths relative to that file."""
    manifest_path = os.path.abspath(manifest_path)
    samples = []
    seen_ids = set()

    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns]
        if missing_columns:
            raise ValueError(
                "Dataset manifest is missing required columns: "
                + ", ".join(missing_columns)
            )

        for line_number, row in enumerate(reader, start=2):
            sample_id = (row.get("sample_id") or "").strip()
            image_path = (row.get("image_path") or "").strip()
            ground_truth = (row.get("ground_truth_label") or "").strip()
            if not sample_id or not image_path or not ground_truth:
                raise ValueError(
                    f"Dataset manifest row {line_number} must provide "
                    "sample_id, image_path, and ground_truth_label"
                )
            if sample_id in seen_ids:
                raise ValueError(
                    f"Dataset manifest row {line_number} duplicates sample_id "
                    f"{sample_id!r}"
                )
            seen_ids.add(sample_id)

            if not os.path.isabs(image_path):
                image_path = os.path.join(os.path.dirname(manifest_path), image_path)
            image_path = os.path.abspath(image_path)
            if not os.path.isfile(image_path):
                raise FileNotFoundError(
                    f"Dataset image for sample {sample_id!r} does not exist: "
                    f"{image_path}"
                )
            samples.append({
                "sample_id": sample_id,
                "image_path": image_path,
                "ground_truth_label": ground_truth,
            })

    if not samples:
        raise ValueError("Dataset manifest contains no labeled image samples")
    return samples


def evaluate_manifest(
    manifest_path: str,
    model_ids: Sequence[str],
    device: str,
    dataset_source: str,
    split: str,
    exclusion_notes: str,
) -> Dict[str, Any]:
    if not dataset_source.strip() or not split.strip():
        raise ValueError("Dataset source and split must be provided")
    samples = load_manifest(manifest_path)
    manifest_path = os.path.abspath(manifest_path)
    with open(manifest_path, "rb") as handle:
        manifest_sha256 = hashlib.sha256(handle.read()).hexdigest()

    registry = ModelRegistry()
    model_results = []
    for model_id in model_ids:
        profile = registry.get_model(model_id)
        if profile is None:
            raise RuntimeError(f"No executable model profile found for {model_id}")
        engine = EdgeInferenceEngine(node_tier="dataset-evaluation", model_registry=registry)
        sample_results = []

        for sample in samples:
            with open(sample["image_path"], "rb") as handle:
                image_bytes = handle.read()
            image_sha256 = hashlib.sha256(image_bytes).hexdigest()
            task = InferenceTask(
                task_id=f"dataset-{model_id}-{sample['sample_id']}",
                deadline_ms=600000.0,
                min_accuracy_pct=0.0,
                model_id=model_id,
                input_data_meta={
                    "ground_truth_label": sample["ground_truth_label"],
                },
            )
            result = engine.execute_inference(
                task,
                profile,
                image_bytes=image_bytes,
                device_override=device,
            )
            if result.get("device_type") != device:
                raise RuntimeError(
                    f"Requested {device} but inference for sample "
                    f"{sample['sample_id']!r} used {result.get('device_type')!r}"
                )
            if result.get("inference_source") != "actual_neural_network":
                raise RuntimeError(
                    f"Sample {sample['sample_id']!r} did not use actual neural-network "
                    "inference"
                )
            if not isinstance(result.get("accuracy_outcome"), bool):
                raise RuntimeError(
                    f"Inference did not return a ground-truth comparison for sample "
                    f"{sample['sample_id']!r}"
                )
            sample_results.append({
                "sample_id": sample["sample_id"],
                "image_sha256": image_sha256,
                "ground_truth_label": sample["ground_truth_label"],
                "predicted_label": result["predicted_label"],
                "correct": result["accuracy_outcome"],
                "confidence": result["confidence_score"],
                "inference_time_ms": result["execution_time_ms"],
            })

        correct_count = sum(item["correct"] for item in sample_results)
        class_totals = {}
        for item in sample_results:
            label = item["ground_truth_label"]
            if label not in class_totals:
                class_totals[label] = {"sample_count": 0, "correct_count": 0}
            class_totals[label]["sample_count"] += 1
            class_totals[label]["correct_count"] += int(item["correct"])
        model_results.append({
            "model_id": model_id,
            "model_version": profile.version,
            "torchvision_weights": {
                "mobilenet_v3_small": "MobileNet_V3_Small_Weights.DEFAULT",
                "resnet18": "ResNet18_Weights.DEFAULT",
            }[model_id],
            "device": device,
            "sample_count": len(sample_results),
            "correct_count": correct_count,
            "top1_accuracy_pct": 100.0 * correct_count / len(sample_results),
            "per_class_top1": [
                {
                    "ground_truth_label": label,
                    **totals,
                    "top1_accuracy_pct": (
                        100.0 * totals["correct_count"] / totals["sample_count"]
                    ),
                }
                for label, totals in sorted(class_totals.items())
            ],
            "samples": sample_results,
        })

    import torch
    import torchvision

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": os.path.splitext(os.path.basename(manifest_path))[0],
        "dataset_source": dataset_source,
        "dataset_split": split,
        "exclusion_notes": exclusion_notes,
        "manifest_sha256": manifest_sha256,
        "label_matching": "case-insensitive exact match against predicted class name",
        "evaluation_type": "actual_neural_network_top1",
        "host": {
            "python": sys.version,
            "platform": sys.platform,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        },
        "results": model_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure top-1 accuracy on a labeled image dataset manifest."
    )
    parser.add_argument("--manifest", required=True, help="CSV with labeled image paths")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dataset-source", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--exclusion-notes", default="none")
    parser.add_argument("--output", required=True, help="Path for the JSON report")
    args = parser.parse_args()

    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

    report = evaluate_manifest(
        args.manifest,
        args.models,
        args.device,
        args.dataset_source,
        args.split,
        args.exclusion_notes,
    )
    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_path = output_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    os.replace(temporary_path, output_path)
    print(json.dumps({
        "output": output_path,
        "results": [
            {
                "model_id": result["model_id"],
                "device": result["device"],
                "sample_count": result["sample_count"],
                "correct_count": result["correct_count"],
                "top1_accuracy_pct": result["top1_accuracy_pct"],
            }
            for result in report["results"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
