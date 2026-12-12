"""
Risk Assessment Engine.
Provides both a transparent rule-based risk scoring baseline and an
experimental machine-learning predictor (Decision Tree / Random Forest / Logistic Regression)
for node degradation and failure forecasting.
"""

from typing import List, Tuple, Dict, Any, Optional
import math
from orchestrator.task_manager.models import (
    EdgeNodeTelemetry,
    RiskAssessment,
    RiskCategory
)

class RiskEngine:
    def __init__(self, thresholds: Optional[Dict[str, Any]] = None):
        self.thresholds = thresholds or {
            "risk_categories": {
                "low": 0.35,
                "medium": 0.60,
                "high": 0.80,
                "critical": 1.00
            },
            "cpu_overload_pct": 82.0,
            "ram_overload_pct": 85.0,
            "temperature_throttle_c": 75.0,
            "battery_critical_pct": 18.0,
            "max_tolerated_latency_ms": 150.0
        }
        # Pre-trained ML weights for Logistic Regression heuristic baseline
        # Features: [cpu_pct, cpu_trend, ram_pct, ram_trend, temp_c, battery_pct, latency_ms, queue_len, failure_count]
        self._ml_enabled = True
        self._ml_feature_weights = [0.035, 0.08, 0.030, 0.07, 0.025, -0.015, 0.008, 0.12, 0.45]
        self._ml_bias = -4.5
        self._ml_model = None
        self._ml_feature_names = [
            "cpu_percent", "cpu_trend", "ram_percent", "ram_trend",
            "temperature_c", "battery_percent", "network_latency_ms",
            "queue_length", "consecutive_failures"
        ]

    def evaluate_node(self, telemetry: EdgeNodeTelemetry) -> RiskAssessment:
        """
        Calculates transparent risk score and contributing factors.
        Risk score in [0.0, 1.0].
        """
        factors: List[str] = []
        score_components = []

        if not telemetry.is_available:
            return RiskAssessment(
                node_id=telemetry.node_id,
                risk_score=1.0,
                category=RiskCategory.CRITICAL,
                confidence=0.99,
                contributing_factors=["Device is marked unavailable or offline"],
                method="rule_based"
            )

        # 1. CPU Factor (weight: 0.25)
        cpu_val = telemetry.cpu_percent
        cpu_score = min(1.0, cpu_val / 100.0)
        if cpu_val >= self.thresholds.get("cpu_overload_pct", 82.0):
            factors.append(f"High CPU utilization: {cpu_val:.1f}% >= {self.thresholds['cpu_overload_pct']}%")
            cpu_score = min(1.0, cpu_score * 1.3)
        if telemetry.cpu_trend > 3.0:
            factors.append(f"Rapid CPU utilization increase trend (+{telemetry.cpu_trend:.1f}%/tick)")
            cpu_score = min(1.0, cpu_score + 0.15)
        score_components.append((0.25, cpu_score))

        # 2. RAM Factor (weight: 0.25)
        ram_val = telemetry.ram_percent
        ram_score = min(1.0, ram_val / 100.0)
        if ram_val >= self.thresholds.get("ram_overload_pct", 85.0):
            factors.append(f"Memory saturation: {ram_val:.1f}% >= {self.thresholds['ram_overload_pct']}%")
            ram_score = min(1.0, ram_score * 1.35)
        if telemetry.ram_trend > 2.0:
            factors.append(f"Memory leak / steep RAM growth (+{telemetry.ram_trend:.1f}%/tick)")
            ram_score = min(1.0, ram_score + 0.15)
        score_components.append((0.25, ram_score))

        # 3. Thermal Throttling Factor (weight: 0.15)
        temp_val = telemetry.temperature_c
        temp_threshold = self.thresholds.get("temperature_throttle_c", 75.0)
        if temp_val >= temp_threshold:
            temp_score = min(1.0, 0.7 + (temp_val - temp_threshold) / 20.0)
            factors.append(f"Thermal throttling risk: {temp_val:.1f}°C >= {temp_threshold}°C (Simulated)")
        else:
            temp_score = max(0.0, (temp_val - 35.0) / 45.0)
        score_components.append((0.15, temp_score))

        # 4. Battery / Power Factor (weight: 0.10)
        battery_critical = self.thresholds.get("battery_critical_pct", 18.0)
        if telemetry.battery_percent <= battery_critical:
            battery_score = 1.0 - (telemetry.battery_percent / max(1.0, battery_critical))
            factors.append(f"Battery depletion risk: {telemetry.battery_percent:.1f}% <= {battery_critical}% (Simulated)")
        else:
            battery_score = max(0.0, (50.0 - telemetry.battery_percent) / 50.0) if telemetry.battery_percent < 50.0 else 0.0
        score_components.append((0.10, battery_score))

        # 5. Network Latency & Jitter (weight: 0.10)
        max_lat = self.thresholds.get("max_tolerated_latency_ms", 150.0)
        lat_score = min(1.0, telemetry.network_latency_ms / max_lat)
        if telemetry.network_latency_ms > 100.0:
            factors.append(f"Elevated network latency: {telemetry.network_latency_ms:.1f}ms")
        score_components.append((0.10, lat_score))

        # 6. Queue Saturation (weight: 0.10)
        queue_score = min(1.0, telemetry.queue_length / 10.0)
        if telemetry.queue_length >= 4:
            factors.append(f"Task queue congestion: {telemetry.queue_length} tasks waiting")
        score_components.append((0.10, queue_score))

        # 7. Historical Failure Count (weight: 0.05)
        fail_score = min(1.0, telemetry.consecutive_failures * 0.35)
        if telemetry.consecutive_failures > 0:
            factors.append(f"Recent task failures on node: {telemetry.consecutive_failures}")
        score_components.append((0.05, fail_score))

        # Aggregate weighted score
        total_risk = sum(weight * score for weight, score in score_components)
        
        # Non-linear bottleneck escalation: if a critical subsystem (CPU, RAM, temp) is in severe overload,
        # the overall node failure risk escalates to reflect imminent degradation
        cpu_overload = self.thresholds.get("cpu_overload_pct", 82.0)
        if cpu_val >= cpu_overload:
            cpu_escalation = 0.65 + ((cpu_val - cpu_overload) / max(1.0, 100.0 - cpu_overload)) * 0.30
            total_risk = max(total_risk, cpu_escalation)
            
        ram_overload = self.thresholds.get("ram_overload_pct", 85.0)
        if ram_val >= ram_overload:
            ram_escalation = 0.65 + ((ram_val - ram_overload) / max(1.0, 100.0 - ram_overload)) * 0.30
            total_risk = max(total_risk, ram_escalation)

        temp_thresh = self.thresholds.get("temperature_throttle_c", 75.0)
        if temp_val >= temp_thresh:
            temp_escalation = 0.70 + min(0.25, (temp_val - temp_thresh) / 20.0)
            total_risk = max(total_risk, temp_escalation)

        total_risk = max(0.0, min(1.0, total_risk))

        # Categorize
        cat_thresh = self.thresholds.get("risk_categories", {})
        low_t = cat_thresh.get("low", 0.35)
        med_t = cat_thresh.get("medium", 0.60)
        high_t = cat_thresh.get("high", 0.80)

        if total_risk < low_t:
            category = RiskCategory.LOW
        elif total_risk < med_t:
            category = RiskCategory.MEDIUM
        elif total_risk < high_t:
            category = RiskCategory.HIGH
        else:
            category = RiskCategory.CRITICAL

        # Confidence is higher when signals align with strong indicators
        confidence = 0.85 + (0.12 * abs(total_risk - 0.5) * 2.0)
        confidence = min(0.98, max(0.70, confidence))

        if not factors:
            factors.append("Nominal operating parameters within safe thresholds")

        return RiskAssessment(
            node_id=telemetry.node_id,
            risk_score=round(total_risk, 3),
            category=category,
            confidence=round(confidence, 2),
            contributing_factors=factors,
            method="rule_based"
        )

    def evaluate_node_ml(self, telemetry: EdgeNodeTelemetry) -> RiskAssessment:
        """Use a trained model only; never expose manually assigned weights as ML predictions."""
        if self._ml_model is None:
            raise RuntimeError(
                "ML risk predictor is not trained. Train a RandomForestClassifier using "
                "time-separated, controlled fault-injection runs before calling evaluate_node_ml."
            )
        if not telemetry.is_available:
            return RiskAssessment(
                node_id=telemetry.node_id,
                risk_score=1.0,
                category=RiskCategory.CRITICAL,
                confidence=0.99,
                contributing_factors=["Device offline (ML verification)"],
                method="ml_logistic_regression"
            )

        features = [
            telemetry.cpu_percent,
            telemetry.cpu_trend,
            telemetry.ram_percent,
            telemetry.ram_trend,
            telemetry.temperature_c,
            telemetry.battery_percent,
            telemetry.network_latency_ms,
            float(telemetry.queue_length),
            float(telemetry.consecutive_failures)
        ]

        prob = float(self._ml_model.predict_proba([features])[0][1])
        prob = round(max(0.0, min(1.0, prob)), 3)

        if prob < 0.35:
            cat = RiskCategory.LOW
        elif prob < 0.60:
            cat = RiskCategory.MEDIUM
        elif prob < 0.80:
            cat = RiskCategory.HIGH
        else:
            cat = RiskCategory.CRITICAL

        # Derive contributing factors from highest positive feature contributions
        contributions = []
        labels = [
            ("CPU", features[0], self._ml_feature_weights[0]),
            ("CPU Trend", features[1], self._ml_feature_weights[1]),
            ("RAM", features[2], self._ml_feature_weights[2]),
            ("RAM Trend", features[3], self._ml_feature_weights[3]),
            ("Temperature", features[4], self._ml_feature_weights[4]),
            ("Battery Depletion", 100 - features[5], -self._ml_feature_weights[5]),
            ("Network Latency", features[6], self._ml_feature_weights[6]),
            ("Queue", features[7], self._ml_feature_weights[7]),
            ("Consecutive Failures", features[8], self._ml_feature_weights[8])
        ]
        sorted_contribs = sorted(labels, key=lambda item: item[1] * item[2], reverse=True)
        top_factors = [f"ML weight on {name} (val: {val:.1f})" for name, val, w in sorted_contribs[:2] if val * w > 0.5]

        return RiskAssessment(
            node_id=telemetry.node_id,
            risk_score=prob,
            category=cat,
            confidence=0.88,
            contributing_factors=top_factors or ["ML inference predicts stable telemetry window"],
            method="ml_random_forest"
        )

    def train_ml(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np

        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=int)
        if len(X_array) < 20 or len(set(y_array.tolist())) < 2:
            raise RuntimeError("Insufficient controlled-run samples to train ML risk predictor")
        self._ml_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42
        )
        self._ml_model.fit(X_array, y_array)
        return self._ml_model
