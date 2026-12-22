export type RiskCategory = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
export type RecoveryAction = 'KEEP' | 'MIGRATE' | 'SWITCH_MODEL' | 'REPLICATE' | 'CLOUD_FALLBACK';
export type TaskStatus = 'PENDING' | 'SCHEDULED' | 'RUNNING' | 'COMPLETED' | 'MIGRATING' | 'FAILED';

export interface EdgeNodeTelemetry {
  nodeId: string;
  name: string;
  tier: 'low' | 'medium' | 'high' | 'cloud';
  timestamp: number;
  cpuPercent: number;
  cpuTrend: number;
  ramUsedMb: number;
  ramTotalMb: number;
  ramPercent: number;
  ramTrend: number;
  gpuAvailable: boolean;
  gpuPercent: number;
  temperatureC: number;
  isTemperatureSimulated: boolean;
  batteryPercent: number;
  isBatterySimulated: boolean;
  networkLatencyMs: number;
  networkMeasurementSource?: string;
  telemetrySource?: string;
  queueLength: number;
  activeTasks: number;
  isAvailable: boolean;
  lastHeartbeat: number;
  consecutiveFailures: number;
  injectedFault: string | null;
  riskScore: number;
  riskCategory: RiskCategory;
  riskConfidence: number;
  contributingFactors: string[];
}

export interface ModelProfile {
  id: string;
  name: string;
  version: string;
  framework: string;
  modelSizeMb: number;
  minRamMb: number;
  top1AccuracyPct: number;
  top5AccuracyPct: number;
  gflops: number;
  parametersMillion: number;
  expectedLatencyMs: Record<string, number>;
  energyCostJoules: number;
  hardwareCompatibility: string[];
}

export interface InferenceTask {
  taskId: string;
  createdAt: number;
  deadlineMs: number;
  minAccuracyPct: number;
  modelId: string;
  assignedNodeId: string | null;
  targetReplicas: string[];
  status: TaskStatus;
  retryCount: number;
  migrationCount: number;
  replicated: boolean;
  isCloudFallback: boolean;
  scheduledAt?: number;
  startedAt?: number;
  completedAt?: number;
  executionTimeMs: number;
  measuredAccuracyPct: number;
  predictedLabel?: string;
  confidenceScore: number;
  energyConsumedJoules: number;
  slaViolated: boolean;
  errorMessage?: string;
}

export interface OrchestratorDecision {
  decisionId: string;
  taskId: string;
  timestamp: number;
  action: RecoveryAction;
  sourceNodeId: string | null;
  targetNodeId: string | null;
  selectedModelId: string;
  riskScoreAtDecision: number;
  rationale: string;
}

export interface ClusterState {
  schedulingAlgorithms?: string[];
  nodes: EdgeNodeTelemetry[];
  cloudWorker: EdgeNodeTelemetry | null;
  tasks: InferenceTask[];
  decisions: OrchestratorDecision[];
  models: ModelProfile[];
  summary: {
    totalNodes: number;
    healthyNodes: number;
    overloadedNodes: number;
    failedNodes: number;
    activeTasks: number;
    completedTasks: number;
    failedTasks: number;
  };
}

export interface BenchmarkMetrics {
  algorithm: string;
  totalTasks: number;
  completed: number;
  failed: number;
  completionRatePct: number;
  failureRatePct: number;
  slaViolations: number;
  slaViolationRatePct: number;
  avgLatencyMs: number | null;
  avgCpuPct: number | null;
  avgRamPct: number | null;
  throughputTasksPerSec: number | null;
  avgRecoveryTimeMs: number | null;
  unnecessaryMigrations: number | null;
  successfulRecoveries: number;
  avgEnergyJoules: number | null;
  migrationsOrRecoveries: number;
}
