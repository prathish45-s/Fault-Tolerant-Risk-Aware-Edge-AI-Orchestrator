"""
Edge AI Inference Engine.
Executes image classification tasks across multiple model architectures.
Measures real elapsed execution latency, evaluates confidence, and calculates energy cost proxy.
"""

import time
import math
import random
import hashlib
from typing import Dict, Any, Tuple, Optional
import io
import os
from orchestrator.task_manager.models import InferenceTask, ModelProfile
from orchestrator.model_manager.registry import ModelRegistry

# Documented classes for Edge Vision Benchmark
IMAGENET_CLASSES = [
    "drone_surveillance_target",
    "autonomous_vehicle",
    "industrial_defect_gear",
    "pedestrian_crossing",
    "traffic_sign_warning",
    "smart_meter_reading",
    "wildfire_smoke_plume",
    "agricultural_crop_blight"
]

class EdgeInferenceEngine:
    def __init__(self, node_tier: str = "medium", model_registry: Optional[ModelRegistry] = None):
        self.node_tier = node_tier
        self.model_registry = model_registry or ModelRegistry()
        self._cache: Dict[str, Any] = {}
        self._categories: Dict[str, Any] = {}
        self._preprocessing: Dict[str, Any] = {}

    def execute_inference(
        self,
        task: InferenceTask,
        model_profile: ModelProfile,
        image_bytes: Optional[bytes] = None,
        fail_probability: float = 0.0,
        device_override: Optional[str] = None
    ) -> Dict[str, Any]:
        if fail_probability > 0.0:
            import random as random_module
            if random_module.random() < fail_probability:
                raise RuntimeError(
                    f"Inference execution failure injected on {self.node_tier}-tier node"
                )

        try:
            import torch
            from torchvision import transforms
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "Actual neural-network inference requires PyTorch, torchvision, and Pillow "
                f"to be installed: {exc}"
            )

        if image_bytes is None:
            image_path = task.input_data_meta.get("image_path")
            if not image_path or not os.path.exists(image_path):
                raise RuntimeError(
                    "Actual inference requires task input_data_meta.image_path or image_bytes "
                    "with a valid local image file."
                )
            with open(image_path, "rb") as image_file:
                image_bytes = image_file.read()

        if device_override == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this execution environment")
        device = torch.device(
            device_override or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model_load_start = time.perf_counter()
        checkpoint_path = None
        checkpoint_sha256 = model_profile.checkpoint_sha256
        if model_profile.checkpoint_location:
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            checkpoint_path = model_profile.checkpoint_location
            if not os.path.isabs(checkpoint_path):
                checkpoint_path = os.path.join(project_root, checkpoint_path)
            checkpoint_path = os.path.abspath(checkpoint_path)
            if not os.path.isfile(checkpoint_path):
                raise RuntimeError(
                    f"Configured fine-tuned checkpoint for {model_profile.id} "
                    f"does not exist: {checkpoint_path}"
                )
        model_key = (
            f"{model_profile.id}:{device.type}:"
            f"{checkpoint_sha256 or 'imagenet-default'}"
        )
        if model_key not in self._cache:
            try:
                checkpoint = None
                if checkpoint_path:
                    if checkpoint_sha256:
                        digest = hashlib.sha256()
                        with open(checkpoint_path, "rb") as checkpoint_file:
                            for chunk in iter(
                                lambda: checkpoint_file.read(1024 * 1024), b""
                            ):
                                digest.update(chunk)
                        if digest.hexdigest() != checkpoint_sha256:
                            raise RuntimeError(
                                f"Checkpoint SHA-256 mismatch for {model_profile.id}"
                            )
                    checkpoint = torch.load(
                        checkpoint_path, map_location="cpu", weights_only=True
                    )
                    categories = checkpoint.get("class_names")
                    if (
                        checkpoint.get("model_id") != model_profile.id
                        or (
                            model_profile.dataset_name
                            and checkpoint.get("dataset_name")
                            != model_profile.dataset_name
                        )
                        or not isinstance(categories, list)
                        or len(categories) != checkpoint.get("num_classes")
                    ):
                        raise RuntimeError(
                            f"Checkpoint metadata is invalid for {model_profile.id}"
                        )
                    if model_profile.id == "mobilenet_v3_small":
                        from torchvision.models import mobilenet_v3_small
                        model = mobilenet_v3_small(weights=None)
                        from torch import nn
                        model.classifier[-1] = nn.Linear(
                            model.classifier[-1].in_features, len(categories)
                        )
                    elif model_profile.id == "resnet18":
                        from torchvision.models import resnet18
                        model = resnet18(weights=None)
                        from torch import nn
                        model.fc = nn.Linear(model.fc.in_features, len(categories))
                    else:
                        raise RuntimeError(
                            f"Model '{model_profile.id}' is not implemented for "
                            "fine-tuned checkpoint inference"
                        )
                    model.load_state_dict(
                        checkpoint["model_state_dict"], strict=True
                    )
                    self._categories[model_key] = categories
                    self._preprocessing[model_key] = checkpoint.get(
                        "preprocessing", {}
                    )
                elif model_profile.id == "mobilenet_v3_small":
                    from torchvision.models import (
                        mobilenet_v3_small,
                        MobileNet_V3_Small_Weights,
                    )
                    model = mobilenet_v3_small(
                        weights=MobileNet_V3_Small_Weights.DEFAULT
                    )
                    self._categories[model_key] = (
                        MobileNet_V3_Small_Weights.DEFAULT.meta["categories"]
                    )
                    self._preprocessing[model_key] = None
                elif model_profile.id == "resnet18":
                    from torchvision.models import resnet18, ResNet18_Weights
                    model = resnet18(weights=ResNet18_Weights.DEFAULT)
                    self._categories[model_key] = (
                        ResNet18_Weights.DEFAULT.meta["categories"]
                    )
                    self._preprocessing[model_key] = None
                else:
                    raise RuntimeError(
                        f"Model '{model_profile.id}' is not implemented for real neural-network inference"
                    )
                model.to(device)
                model.eval()
                self._cache[model_key] = model
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to load pretrained weights for {model_profile.id}. "
                    "Network access or cached torchvision weights are required. "
                    f"Original error: {exc}"
                )
        model_load_ms = (time.perf_counter() - model_load_start) * 1000.0

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Invalid image input: {exc}")

        checkpoint_preprocessing = self._preprocessing.get(model_key)
        if checkpoint_preprocessing:
            preprocess = transforms.Compose([
                transforms.Resize(
                    checkpoint_preprocessing.get("resize_short_edge", 256)
                ),
                transforms.CenterCrop(
                    checkpoint_preprocessing.get("center_crop", 224)
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    checkpoint_preprocessing.get(
                        "mean", [0.485, 0.456, 0.406]
                    ),
                    checkpoint_preprocessing.get(
                        "std", [0.229, 0.224, 0.225]
                    ),
                ),
            ])
        elif model_profile.id == "mobilenet_v3_small":
            from torchvision.models import MobileNet_V3_Small_Weights
            preprocess = MobileNet_V3_Small_Weights.DEFAULT.transforms()
        else:
            from torchvision.models import ResNet18_Weights
            preprocess = ResNet18_Weights.DEFAULT.transforms()

        tensor = preprocess(image).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_start = time.perf_counter()
        with torch.inference_mode():
            logits = self._cache[model_key](tensor)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_index = probabilities.max(dim=1)
            top5_indices = probabilities.topk(
                min(5, probabilities.shape[1]), dim=1
            ).indices
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        categories = self._categories[model_key]
        predicted_class = categories[predicted_index.item()]
        top5_classes = [
            categories[index] for index in top5_indices[0].tolist()
        ]
        confidence_score = float(confidence.item())
        ground_truth = task.input_data_meta.get("ground_truth_label")
        accuracy_outcome = None
        if ground_truth is not None:
            accuracy_outcome = (str(predicted_class).lower() == str(ground_truth).lower())
        execution_time_ms = round(inference_ms, 3)
        sla_violated = execution_time_ms > task.deadline_ms

        return {
            "task_id": task.task_id,
            "model_id": model_profile.id,
            "model_version": model_profile.version,
            "model_name": model_profile.name,
            "backend": "PyTorch",
            "device_type": device.type,
            "execution_time_ms": execution_time_ms,
            "model_loading_time_ms": round(model_load_ms, 3),
            "inference_source": "actual_neural_network",
            "measured_accuracy_pct": (100.0 if accuracy_outcome else 0.0) if accuracy_outcome is not None else None,
            "predicted_label": predicted_class,
            "top5_labels": top5_classes,
            "ground_truth_label": ground_truth,
            "accuracy_outcome": accuracy_outcome,
            "confidence_score": round(confidence_score, 6),
            "checkpoint_sha256": checkpoint_sha256,
            "energy_consumed_joules": None,
            "energy_measurement_method": "not_measured",
            "tier": self.node_tier,
            "sla_violated": sla_violated
        }
