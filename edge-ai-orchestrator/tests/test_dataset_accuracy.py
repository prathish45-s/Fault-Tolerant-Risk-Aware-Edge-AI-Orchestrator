import csv
import os
import sys
import tempfile
import unittest
from unittest.mock import patch


current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

from experiments.dataset_accuracy import evaluate_manifest, load_manifest


class TestDatasetAccuracy(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="dataset-accuracy-tests-")
        self.addCleanup(self.temp_dir.cleanup)
        self.manifest_path = os.path.join(self.temp_dir.name, "manifest.csv")
        self.image_paths = []
        for index in range(2):
            image_path = os.path.join(self.temp_dir.name, f"sample-{index}.jpg")
            with open(image_path, "wb") as handle:
                handle.write(f"test-image-{index}".encode("ascii"))
            self.image_paths.append(image_path)
        with open(self.manifest_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=(
                "sample_id", "image_path", "ground_truth_label",
            ))
            writer.writeheader()
            for index, image_path in enumerate(self.image_paths):
                writer.writerow({
                    "sample_id": f"sample-{index}",
                    "image_path": os.path.basename(image_path),
                    "ground_truth_label": f"Class {index}",
                })

    def test_load_manifest_resolves_relative_images(self):
        samples = load_manifest(self.manifest_path)

        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["image_path"], self.image_paths[0])

    def test_load_manifest_rejects_duplicate_sample_ids(self):
        with open(self.manifest_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=(
                "sample_id", "image_path", "ground_truth_label",
            ))
            writer.writeheader()
            for index, image_path in enumerate(self.image_paths):
                writer.writerow({
                    "sample_id": "duplicate",
                    "image_path": os.path.basename(image_path),
                    "ground_truth_label": f"Class {index}",
                })

        with self.assertRaisesRegex(ValueError, "duplicates sample_id"):
            load_manifest(self.manifest_path)

    def test_evaluate_manifest_reports_per_sample_top1_accuracy(self):
        def fake_inference(engine, task, profile, image_bytes, device_override):
            self.assertEqual(engine.node_tier, "dataset-evaluation")
            self.assertEqual(profile.id, "mobilenet_v3_small")
            self.assertIn(image_bytes, (b"test-image-0", b"test-image-1"))
            index = int(task.task_id.rsplit("-", 1)[-1])
            return {
                "device_type": device_override,
                "inference_source": "actual_neural_network",
                "accuracy_outcome": index == 0,
                "predicted_label": "Class 0" if index == 0 else "Wrong class",
                "confidence_score": 0.9,
                "execution_time_ms": 3.0,
            }

        with patch(
            "experiments.dataset_accuracy.EdgeInferenceEngine.execute_inference",
            new=fake_inference,
        ):
            report = evaluate_manifest(
                self.manifest_path,
                ["mobilenet_v3_small"],
                "cpu",
                "test fixture",
                "validation",
                "none",
            )

        result = report["results"][0]
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["correct_count"], 1)
        self.assertEqual(result["top1_accuracy_pct"], 50.0)
        self.assertEqual(
            [item["top1_accuracy_pct"] for item in result["per_class_top1"]],
            [100.0, 0.0],
        )
        self.assertEqual(
            [sample["correct"] for sample in result["samples"]],
            [True, False],
        )
        self.assertTrue(all(sample["image_sha256"] for sample in result["samples"]))


if __name__ == "__main__":
    unittest.main()
