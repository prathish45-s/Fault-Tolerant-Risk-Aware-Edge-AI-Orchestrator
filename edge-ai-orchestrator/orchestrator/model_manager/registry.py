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
            
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.dataset_info = data.get("dataset", "ImageNet-1K")
                for m in data.get("models", []):
                    profile = ModelProfile(
                        id=m["id"],
                        name=m["name"],
                        version=m["version"],
                        framework=m["framework"],
                        model_size_mb=float(m["model_size_mb"]),
                        min_ram_mb=float(m["min_ram_mb"]),
                        top1_accuracy_pct=float(m["top1_accuracy_pct"]),
                        top5_accuracy_pct=float(m["top5_accuracy_pct"]),
                        gflops=float(m["gflops"]),
                        parameters_million=float(m["parameters_million"]),
                        expected_latency_ms=m["expected_latency_ms"],
                        energy_cost_joules=float(m["energy_cost_joules"]),
                        hardware_compatibility=m["hardware_compatibility"]
                    )
                    self.models[profile.id] = profile
        except Exception as e:
            print(f"[ModelRegistry] Failed to load config {file_path}: {e}, using defaults.")
            self._init_defaults()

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
        3. Documented Top-1 accuracy >= min_accuracy_pct
        """
        feasible = []
        for model in self.models.values():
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
            candidates = [m for m in self.models.values() if m.min_ram_mb <= available_ram_mb]
            if candidates:
                candidates.sort(key=lambda m: m.expected_latency_ms.get(node_tier, 999.0))
                return candidates[0]
            return None
        if prefer_speed:
            feasible.sort(key=lambda m: m.expected_latency_ms.get(node_tier, 999.0))
        return feasible[0]
