"""Independently recompute held-out Oxford-IIIT Pet metrics without training."""

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone

from oxford_pet_evaluation import (
    MODEL_IDS,
    PetImageDataset,
    evaluate_test_set,
    image_transforms,
    prepare_dataset,
)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT = os.path.join(ROOT, "experiments", "results", "research_validation")
CHECKPOINTS = os.path.join(ROOT, "experiments", "results", "dataset_evaluation", "checkpoints")
HISTORICAL_REPORT = os.path.join(ROOT, "experiments", "results", "dataset_evaluation", "evaluation_report.json")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = prepare_dataset(
        data_root=os.path.join(ROOT, "datasets"),
        output_dir=args.output_dir,
        seed=42,
        validation_fraction=0.2,
        download=False,
    )
    transform = image_transforms(training=False)
    test_dataset = PetImageDataset(
        dataset["test_dataset"], list(range(len(dataset["test_dataset"]))), transform
    )
    validation_dataset = PetImageDataset(
        dataset["trainval_dataset"], dataset["validation_indexes"], transform
    )

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    old_report = json.load(open(HISTORICAL_REPORT, encoding="utf-8"))
    results = []
    predictions = []
    for model_id in MODEL_IDS:
        checkpoint = os.path.join(CHECKPOINTS, f"{model_id}_oxford_iiit_pet_37.pth")
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(checkpoint)
        metrics, rows = evaluate_test_set(
            model_id=model_id,
            checkpoint_path=checkpoint,
            test_dataset=test_dataset,
            validation_dataset=validation_dataset,
            class_names=dataset["class_names"],
            requested_device=args.device,
            warmup_count=10,
        )
        previous = next(item for item in old_report["test_results"] if item["model_id"] == model_id)
        same_metrics = all(
            abs(float(metrics[field]) - float(previous[field])) < 1e-8
            for field in (
                "top1_accuracy_pct", "top5_accuracy_pct", "macro_precision",
                "macro_recall", "macro_f1",
            )
        )
        same_matrix = metrics["confusion_matrix"] == previous["confusion_matrix"]
        metrics["checkpoint_sha256_verified"] = (
            metrics["checkpoint_sha256"] == sha256_file(checkpoint)
        )
        metrics["matches_preserved_metrics"] = same_metrics
        metrics["matches_preserved_confusion_matrix"] = same_matrix
        metrics["image_hashes_verified"] = all(len(row["image_sha256"]) == 64 for row in rows)
        if not metrics["checkpoint_sha256_verified"] or not metrics["image_hashes_verified"]:
            raise RuntimeError(f"Hash verification failed for {model_id}")
        results.append(metrics)
        predictions.extend(rows)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(
            result["matches_preserved_metrics"]
            and result["matches_preserved_confusion_matrix"]
            and result["checkpoint_sha256_verified"]
            and result["image_hashes_verified"]
            for result in results
        ) else "FAIL",
        "dataset_manifest_sha256": sha256_file(dataset["manifest_path"]),
        "split_counts": dataset["manifest"]["split_counts"],
        "test_split": "official test",
        "device_requested": args.device,
        "training_performed": False,
        "models": results,
    }
    json_path = os.path.join(args.output_dir, "dataset_metrics_independent.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    csv_path = os.path.join(args.output_dir, "dataset_predictions_independent.csv")
    columns = list(predictions[0]) if predictions else []
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps({
        "status": report["status"],
        "output": json_path,
        "predictions": csv_path,
        "models": [{
            key: result[key] for key in (
                "model_id", "sample_count", "top1_accuracy_pct",
                "top5_accuracy_pct", "macro_precision", "macro_recall",
                "macro_f1", "matches_preserved_metrics",
                "matches_preserved_confusion_matrix", "checkpoint_sha256_verified",
            )
        } for result in results],
    }, indent=2))


if __name__ == "__main__":
    main()
