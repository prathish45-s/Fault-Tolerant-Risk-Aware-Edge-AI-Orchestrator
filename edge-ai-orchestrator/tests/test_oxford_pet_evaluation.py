import hashlib
import os
import sys
import tempfile
import unittest
from dataclasses import replace


project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

from edge_agents.inference.engine import EdgeInferenceEngine
from experiments.oxford_pet_evaluation import (
    DATASET_NAME,
    build_pet_model,
    load_pet_checkpoint,
    percentile,
    stratified_split_indices,
)
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.task_manager.models import InferenceTask


class TestOxfordPetEvaluation(unittest.TestCase):
    def test_stratified_split_is_deterministic_and_preserves_each_class(self):
        labels = [label for label in range(3) for _ in range(10)]
        train_a, validation_a = stratified_split_indices(labels, 0.2, 42)
        train_b, validation_b = stratified_split_indices(labels, 0.2, 42)

        self.assertEqual((train_a, validation_a), (train_b, validation_b))
        self.assertFalse(set(train_a).intersection(validation_a))
        self.assertEqual(len(train_a) + len(validation_a), len(labels))
        for label in range(3):
            self.assertEqual(
                sum(labels[index] == label for index in validation_a), 2
            )

    def test_percentile_interpolates_between_samples(self):
        self.assertEqual(percentile([1.0, 3.0, 5.0, 7.0], 50), 4.0)

    def test_registry_loads_validation_profile_fields(self):
        with tempfile.TemporaryDirectory(prefix="pet-registry-test-") as directory:
            path = os.path.join(directory, "models.json")
            model = {
                "id": "mobilenet_v3_small",
                "name": "MobileNetV3-Small",
                "version": "oxford-pets-test",
                "framework": "PyTorch",
                "model_size_mb": 10.0,
                "min_ram_mb": 100.0,
                "top1_accuracy_pct": 79.0,
                "top5_accuracy_pct": 94.0,
                "gflops": 0.06,
                "parameters_million": 2.5,
                "expected_latency_ms": {
                    "low": 10.0,
                    "medium": 10.0,
                    "high": 5.0,
                    "cloud": 10.0,
                },
                "energy_cost_joules": 0.0,
                "hardware_compatibility": ["cpu", "gpu"],
                "dataset_name": DATASET_NAME,
                "validation_accuracy_pct": 81.0,
                "validation_top5_accuracy_pct": 97.0,
                "test_accuracy_pct": 79.0,
                "checkpoint_location": "checkpoint.pth",
                "checkpoint_sha256": "abc123",
            }
            import json

            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"dataset": DATASET_NAME, "models": [model]}, handle)

            registry = ModelRegistry(path)
            profile = registry.get_model("mobilenet_v3_small")

            self.assertEqual(profile.top1_accuracy_pct, 81.0)
            self.assertEqual(profile.top5_accuracy_pct, 97.0)
            self.assertEqual(profile.validation_accuracy_pct, 81.0)
            self.assertEqual(profile.test_accuracy_pct, 79.0)
            self.assertEqual(profile.checkpoint_sha256, "abc123")
            self.assertEqual(
                len(registry.find_feasible_models("low", 100.0, 100.0, 80.0)),
                1,
            )
            self.assertEqual(
                registry.find_feasible_models("low", 100.0, 100.0, 82.0),
                [],
            )

    def test_finetuned_checkpoint_inference_does_not_invent_accuracy(self):
        import torch
        from PIL import Image

        class_names = [f"Pet {index}" for index in range(37)]
        model = build_pet_model("resnet18", 37, pretrained=False)
        checkpoint = {
            "model_id": "resnet18",
            "dataset_name": DATASET_NAME,
            "class_names": class_names,
            "num_classes": len(class_names),
            "model_state_dict": model.state_dict(),
            "preprocessing": {
                "resize_short_edge": 256,
                "center_crop": 224,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        }

        with tempfile.TemporaryDirectory(prefix="pet-checkpoint-test-") as directory:
            checkpoint_path = os.path.join(directory, "resnet18.pth")
            torch.save(checkpoint, checkpoint_path)
            with open(checkpoint_path, "rb") as handle:
                checkpoint_sha256 = hashlib.sha256(handle.read()).hexdigest()
            profile = replace(
                ModelRegistry().get_model("resnet18"),
                dataset_name=DATASET_NAME,
                checkpoint_location=checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
            )
            engine = EdgeInferenceEngine(
                node_tier="test", model_registry=ModelRegistry()
            )
            image_buffer = __import__("io").BytesIO()
            Image.new("RGB", (240, 240), color="blue").save(
                image_buffer, format="JPEG"
            )
            result = engine.execute_inference(
                InferenceTask(
                    task_id="pet-no-ground-truth",
                    deadline_ms=10000.0,
                    min_accuracy_pct=0.0,
                    model_id="resnet18",
                ),
                profile,
                image_bytes=image_buffer.getvalue(),
                device_override="cpu",
            )

        self.assertEqual(result["device_type"], "cpu")
        self.assertIn(result["predicted_label"], class_names)
        self.assertEqual(len(result["top5_labels"]), 5)
        self.assertIsNone(result["ground_truth_label"])
        self.assertIsNone(result["accuracy_outcome"])
        self.assertIsNone(result["measured_accuracy_pct"])


if __name__ == "__main__":
    unittest.main()
