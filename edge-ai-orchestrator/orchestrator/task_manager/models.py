"""
Data models and schemas for the Edge AI Orchestrator.
Using standard Python dataclasses and enums for portability and reliability.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Any
import time
import uuid

class TaskStatus(str, Enum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    SCHEDULED = "SCHEDULED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    MIGRATING = "MIGRATING"
    FAILED = "FAILED"
    DROPPED = "DROPPED"

class RiskCategory(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class RecoveryAction(str, Enum):
    KEEP = "KEEP"
    MIGRATE = "MIGRATE"
    SWITCH_MODEL = "SWITCH_MODEL"
    REPLICATE = "REPLICATE"
    CLOUD_FALLBACK = "CLOUD_FALLBACK"

class SchedulingAlgorithm(str, Enum):
    ROUND_ROBIN = "ROUND_ROBIN"
    LEAST_LOADED = "LEAST_LOADED"
    FIXED_THRESHOLD = "FIXED_THRESHOLD"
    PROPOSED_RISK_AWARE = "PROPOSED_RISK_AWARE"
    PREGAN_PLUS_FROZEN = "PREGAN_PLUS_FROZEN"
    DDQN_COLLECT = "DDQN_COLLECT"
    RISK_AWARE_DDQN = "RISK_AWARE_DDQN"

    @property
    def uses_risk_recovery(self):
        return self in (self.PROPOSED_RISK_AWARE, self.DDQN_COLLECT, self.RISK_AWARE_DDQN)

@dataclass
class EdgeNodeTelemetry:
    node_id: str
    name: str = ""
    tier: str = "unknown"
    timestamp: float = field(default_factory=time.time)
    cpu_percent: float = 0.0
    cpu_trend: float = 0.0  # slope over last N ticks (%/tick)
    ram_used_mb: float = 0.0
    ram_total_mb: float = 4096.0
    ram_percent: float = 0.0
    ram_trend: float = 0.0
    gpu_available: bool = False
    gpu_percent: float = 0.0
    temperature_c: float = 45.0  # labeled simulated or real
    is_temperature_simulated: bool = True
    battery_percent: float = 100.0  # labeled simulated
    is_battery_simulated: bool = True
    network_latency_ms: float = 20.0
    network_measurement_source: str = "unknown"
    queue_length: int = 0
    active_tasks: int = 0
    is_available: bool = True
    last_heartbeat: float = field(default_factory=time.time)
    consecutive_failures: int = 0
    injected_fault: Optional[str] = None
    telemetry_source: str = "psutil_or_cgroup"
    disk_io_bytes: Optional[int] = None  # Cumulative cgroup v2 reads plus writes.

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class RiskAssessment:
    node_id: str
    risk_score: float  # 0.0 to 1.0
    category: RiskCategory
    confidence: float  # 0.0 to 1.0
    contributing_factors: List[str]
    method: str = "rule_based"  # or "ml_random_forest"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["category"] = self.category.value
        return res

@dataclass
class ModelProfile:
    id: str
    name: str
    version: str
    framework: str
    model_size_mb: float
    min_ram_mb: float
    top1_accuracy_pct: float
    top5_accuracy_pct: float
    gflops: float
    parameters_million: float
    expected_latency_ms: Dict[str, float]
    energy_cost_joules: float
    hardware_compatibility: List[str]
    dataset_name: Optional[str] = None
    validation_accuracy_pct: Optional[float] = None
    validation_top5_accuracy_pct: Optional[float] = None
    test_accuracy_pct: Optional[float] = None
    test_top5_accuracy_pct: Optional[float] = None
    mean_inference_latency_ms: Optional[float] = None
    p95_inference_latency_ms: Optional[float] = None
    latency_profile_device: Optional[str] = None
    inference_latency_by_device: Dict[str, Dict[str, float]] = field(default_factory=dict)
    checkpoint_location: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    validation_split: Optional[str] = None
    test_split: Optional[str] = None
    latency_profile_statistic: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class InferenceTask:
    task_id: str = field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    created_at: float = field(default_factory=time.time)
    deadline_ms: float = 300.0  # SLA maximum allowable execution latency
    min_accuracy_pct: float = 65.0
    model_id: str = "mobilenet_v3_small"
    assigned_node_id: Optional[str] = None
    target_replicas: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    retry_count: int = 0
    migration_count: int = 0
    replicated: bool = False
    is_cloud_fallback: bool = False
    algorithm: SchedulingAlgorithm = SchedulingAlgorithm.PROPOSED_RISK_AWARE
    input_data_meta: Dict[str, Any] = field(default_factory=dict)
    
    # Execution metrics
    scheduled_at: Optional[float] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    execution_time_ms: float = 0.0
    measured_accuracy_pct: Optional[float] = None
    predicted_label: Optional[str] = None
    confidence_score: float = 0.0
    energy_consumed_joules: Optional[float] = None
    sla_violated: bool = False
    e2e_sla_violated: bool = False
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["status"] = self.status.value
        res["algorithm"] = self.algorithm.value
        return res

@dataclass
class OrchestratorDecision:
    decision_id: str = field(default_factory=lambda: f"dec-{uuid.uuid4().hex[:8]}")
    task_id: str = ""
    timestamp: float = field(default_factory=time.time)
    action: RecoveryAction = RecoveryAction.KEEP
    source_node_id: Optional[str] = None
    target_node_id: Optional[str] = None
    selected_model_id: str = ""
    risk_score_at_decision: float = 0.0
    rationale: str = ""
    scoring_breakdown: Dict[str, float] = field(default_factory=dict)
    sla_feasibility: bool = True
    policy_trace: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["action"] = self.action.value
        return res
