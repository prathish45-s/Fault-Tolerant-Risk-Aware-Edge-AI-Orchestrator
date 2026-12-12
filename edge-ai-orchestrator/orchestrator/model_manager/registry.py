"""
Model Registry and Manager.
Maintains model profiles, documented accuracy benchmarks, memory requirements,
and handles model selection constraints.
"""

import json
import os
from typing import Dict, List, Optional
from orchestrator.task_manager.models import ModelProfile

class ModelRegistry:
    def __init__(self, config_path: Optional[str] = None):
        self.models: Dict[str, ModelProfile] = {}
        self.dataset_info: str = "ImageNet-1K"
        
        if config_path is None:
            # Default to config directory relative to this file
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            config_path = os.path.join(base_dir, "config", "models_registry.json")
            
        self.load_registry(config_path)

    def load_registry(self, file_path: str):
        if not os.path.exists(file_path):
            # Fallback inline defaults
            self._init_defaults()
            return

        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        self.dataset_info = data.get("dataset", "ImageNet-1K")
        self.models.clear()
        for model_data in data.get("models", []):
            profile = ModelProfile(
                id=model_data["id"],
                name=model_data["name"],
                version=model_data["version"],
                framework=model_data["framework"],
                model_size_mb=float(model_data["model_size_mb"]),
                min_ram_mb=float(model_data["min_ram_mb"]),
                # Runtime feasibility and model selection must use validation
                # performance. Held-out test metrics are reporting-only.
                top1_accuracy_pct=float(
                    model_data.get("validation_accuracy_pct")
                    if model_data.get("validation_accuracy_pct") is not None
                    else model_data["top1_accuracy_pct"]
                ),
                top5_accuracy_pct=float(
                    model_data.get("validation_top5_accuracy_pct")
                    if model_data.get("validation_top5_accuracy_pct") is not None
                    else model_data["top5_accuracy_pct"]
                ),
                gflops=float(model_data["gflops"]),
                parameters_million=float(model_data["parameters_million"]),
                expected_latency_ms={
                    tier: float(latency)
                    for tier, latency in model_data["expected_latency_ms"].items()
                },
                energy_cost_joules=float(model_data["energy_cost_joules"]),
                hardware_compatibility=list(model_data["hardware_compatibility"]),
                dataset_name=model_data.get("dataset_name"),
                validation_accuracy_pct=(
                    float(model_data["validation_accuracy_pct"])
                    if model_data.get("validation_accuracy_pct") is not None
                    else None
                ),
                validation_top5_accuracy_pct=(
                    float(model_data["validation_top5_accuracy_pct"])
                    if model_data.get("validation_top5_accuracy_pct") is not None
                    else None
                ),
                test_accuracy_pct=(
                    float(model_data["test_accuracy_pct"])
                    if model_data.get("test_accuracy_pct") is not None
                    else None
                ),
                test_top5_accuracy_pct=(
                    float(model_data["test_top5_accuracy_pct"])
                    if model_data.get("test_top5_accuracy_pct") is not None
                    else None
                ),
                mean_inference_latency_ms=(
                    float(model_data["mean_inference_latency_ms"])
                    if model_data.get("mean_inference_latency_ms") is not None
                    else None
                ),
                p95_inference_latency_ms=(
                    float(model_data["p95_inference_latency_ms"])
                    if model_data.get("p95_inference_latency_ms") is not None
                    else None
                ),
                latency_profile_device=model_data.get("latency_profile_device"),
                inference_latency_by_device=model_data.get(
                    "inference_latency_by_device", {}
                ),
                checkpoint_location=model_data.get("checkpoint_location"),
                checkpoint_sha256=model_data.get("checkpoint_sha256"),
                validation_split=model_data.get("validation_split"),
                test_split=model_data.get("test_split"),
                latency_profile_statistic=model_data.get(
                    "latency_profile_statistic"
                ),
            )
            self.models[profile.id] = profile

    def _init_defaults(self):
        default_small = ModelProfile(
            id="mobilenet_v3_small",
            name="MobileNetV3-Small",
            version="v1.0",
            framework="PyTorch / ONNX",
            model_size_mb=9.8,
            min_ram_mb=180.0,
            top1_accuracy_pct=67.4,
            top5_accuracy_pct=87.2,
            gflops=0.06,
            parameters_million=2.5,
            expected_latency_ms={"low": 75.0, "medium": 38.0, "high": 12.0, "cloud": 18.0},
            energy_cost_joules=0.85,
            hardware_compatibility=["cpu", "gpu", "tpu"]
        )
        default_large = ModelProfile(
            id="resnet18",
            name="ResNet-18",
            version="v1.5",
            framework="PyTorch / ONNX",
            model_size_mb=44.6,
            min_ram_mb=512.0,
            top1_accuracy_pct=69.8,
            top5_accuracy_pct=89.1,
            gflops=1.82,
            parameters_million=11.7,
            expected_latency_ms={"low": 320.0, "medium": 95.0, "high": 28.0, "cloud": 30.0},
            energy_cost_joules=3.40,
            hardware_compatibility=["cpu", "gpu"]
        )
        self.models[default_small.id] = default_small
        self.models[default_large.id] = default_large

    def get_model(self, model_id: str) -> Optional[ModelProfile]:
        return self.models.get(model_id)

    def list_models(self) -> List[ModelProfile]:
        return list(self.models.values())

    def find_feasible_models(
        self,
        node_tier: str,
        available_ram_mb: float,
        deadline_ms: float,
        min_accuracy_pct: float
    ) -> List[ModelProfile]:
        """
        Finds all models that satisfy hard constraints:
        1. Memory requirement <= available_ram_mb
        2. Expected latency on node_tier <= deadline_ms
        3. Validation-set Top-1 accuracy >= min_accuracy_pct
        """
        feasible = []
        executable_model_ids = {"mobilenet_v3_small", "resnet18"}
        for model in self.models.values():
            if model.id not in executable_model_ids:
                continue
            if model.min_ram_mb > available_ram_mb:
                continue
            expected_lat = model.expected_latency_ms.get(node_tier, 999.0)
            if expected_lat > deadline_ms:
                continue
            if model.top1_accuracy_pct < min_accuracy_pct:
                continue
            feasible.append(model)
            
        # Sort by best accuracy descending, then lowest latency
        feasible.sort(key=lambda m: (m.top1_accuracy_pct, -m.expected_latency_ms.get(node_tier, 999.0)), reverse=True)
        return feasible

    def select_best_model(
        self,
        node_tier: str,
        available_ram_mb: float,
        deadline_ms: float,
        min_accuracy_pct: float,
        prefer_speed: bool = False
    ) -> Optional[ModelProfile]:
        feasible = self.find_feasible_models(node_tier, available_ram_mb, deadline_ms, min_accuracy_pct)
        if not feasible:
            # If no model strictly meets min accuracy, fallback to fastest model fitting RAM
            executable_model_ids = {"mobilenet_v3_small", "resnet18"}
            candidates = [
                m for m in self.models.values()
                if m.id in executable_model_ids and m.min_ram_mb <= available_ram_mb
            ]
            if candidates:
                candidates.sort(key=lambda m: m.expected_latency_ms.get(node_tier, 999.0))
                return candidates[0]
            return None
        if prefer_speed:
            feasible.sort(key=lambda m: m.expected_latency_ms.get(node_tier, 999.0))
        return feasible[0]
