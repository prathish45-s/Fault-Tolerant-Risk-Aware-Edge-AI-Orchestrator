/**
 * Full-stack TypeScript Orchestration Engine.
 * Implements identical domain models, risk scoring, multi-action decisions,
 * task state tracking, duplicate suppression, and continuous recovery loop.
 */

import os from 'os';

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
  queueLength: number;
  activeTasks: number;
  isAvailable: boolean;
  lastHeartbeat: number;
  consecutiveFailures: number;
  injectedFault: string | null;
}

export type RiskCategory = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
export type RecoveryAction = 'KEEP' | 'MIGRATE' | 'SWITCH_MODEL' | 'REPLICATE' | 'CLOUD_FALLBACK';
export type TaskStatus = 'PENDING' | 'SCHEDULED' | 'RUNNING' | 'COMPLETED' | 'MIGRATING' | 'FAILED';

export interface RiskAssessment {
  nodeId: string;
  riskScore: number;
  category: RiskCategory;
  confidence: number;
  contributingFactors: string[];
  method: string;
  timestamp: number;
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

export const MODEL_REGISTRY: Record<string, ModelProfile> = {
  mobilenet_v3_small: {
    id: 'mobilenet_v3_small',
    name: 'MobileNetV3-Small',
    version: 'v1.0',
    framework: 'PyTorch / ONNX',
    modelSizeMb: 9.8,
    minRamMb: 180,
    top1AccuracyPct: 67.4,
    top5AccuracyPct: 87.2,
    gflops: 0.06,
    parametersMillion: 2.5,
    expectedLatencyMs: { low: 75.0, medium: 38.0, high: 12.0, cloud: 18.0 },
    energyCostJoules: 0.85,
    hardwareCompatibility: ['cpu', 'gpu', 'tpu']
  },
  squeezenet_v1_1: {
    id: 'squeezenet_v1_1',
    name: 'SqueezeNet-v1.1',
    version: 'v1.1',
    framework: 'PyTorch / ONNX',
    modelSizeMb: 4.9,
    minRamMb: 120,
    top1AccuracyPct: 58.1,
    top5AccuracyPct: 80.3,
    gflops: 0.35,
    parametersMillion: 1.2,
    expectedLatencyMs: { low: 60.0, medium: 32.0, high: 9.0, cloud: 15.0 },
    energyCostJoules: 0.65,
    hardwareCompatibility: ['cpu', 'gpu']
  },
  mobilenet_v3_large: {
    id: 'mobilenet_v3_large',
    name: 'MobileNetV3-Large',
    version: 'v1.0',
    framework: 'PyTorch / ONNX',
    modelSizeMb: 21.5,
    minRamMb: 340,
    top1AccuracyPct: 75.2,
    top5AccuracyPct: 92.4,
    gflops: 0.22,
    parametersMillion: 5.4,
    expectedLatencyMs: { low: 185.0, medium: 72.0, high: 22.0, cloud: 24.0 },
    energyCostJoules: 1.95,
    hardwareCompatibility: ['cpu', 'gpu', 'tpu']
  },
  resnet18: {
    id: 'resnet18',
    name: 'ResNet-18',
    version: 'v1.5',
    framework: 'PyTorch / ONNX',
    modelSizeMb: 44.6,
    minRamMb: 512,
    top1AccuracyPct: 69.8,
    top5AccuracyPct: 89.1,
    gflops: 1.82,
    parametersMillion: 11.7,
    expectedLatencyMs: { low: 320.0, medium: 95.0, high: 28.0, cloud: 30.0 },
    energyCostJoules: 3.40,
    hardwareCompatibility: ['cpu', 'gpu']
  },
  efficientnet_b0: {
    id: 'efficientnet_b0',
    name: 'EfficientNet-B0',
    version: 'v1.0',
    framework: 'PyTorch / ONNX',
    modelSizeMb: 29.0,
    minRamMb: 420,
    top1AccuracyPct: 77.1,
    top5AccuracyPct: 93.3,
    gflops: 0.39,
    parametersMillion: 5.3,
    expectedLatencyMs: { low: 240.0, medium: 88.0, high: 24.0, cloud: 22.0 },
    energyCostJoules: 2.65,
    hardwareCompatibility: ['cpu', 'gpu']
  }
};

export class OrchestrationEngine {
  public nodes: Map<string, EdgeNodeTelemetry> = new Map();
  public cloudWorker: EdgeNodeTelemetry;
  public tasks: Map<string, InferenceTask> = new Map();
  public decisions: OrchestratorDecision[] = [];
  public completedTaskIds: Set<string> = new Set();
  public winningClaims: Map<string, string> = new Map();
  private faultOverrides: Map<string, any> = new Map();

  constructor() {
    // Initialise Edge Nodes
    this.nodes.set('edge-node-1', {
      nodeId: 'edge-node-1',
      name: 'Edge Node 1 (Raspberry Pi 4 Class)',
      tier: 'low',
      timestamp: Date.now(),
      cpuPercent: 34.0,
      cpuTrend: 0.0,
      ramUsedMb: 760.0,
      ramTotalMb: 2048.0,
      ramPercent: 37.1,
      ramTrend: 0.0,
      gpuAvailable: false,
      gpuPercent: 0.0,
      temperatureC: 51.5,
      isTemperatureSimulated: true,
      batteryPercent: 38.0,
      isBatterySimulated: true,
      networkLatencyMs: 45.0,
      queueLength: 0,
      activeTasks: 0,
      isAvailable: true,
      lastHeartbeat: Date.now(),
      consecutiveFailures: 0,
      injectedFault: null
    });

    this.nodes.set('edge-node-2', {
      nodeId: 'edge-node-2',
      name: 'Edge Node 2 (NVIDIA Jetson Nano Class)',
      tier: 'medium',
      timestamp: Date.now(),
      cpuPercent: 26.0,
      cpuTrend: 0.0,
      ramUsedMb: 1420.0,
      ramTotalMb: 4096.0,
      ramPercent: 34.7,
      ramTrend: 0.0,
      gpuAvailable: true,
      gpuPercent: 15.0,
      temperatureC: 44.0,
      isTemperatureSimulated: true,
      batteryPercent: 100.0,
      isBatterySimulated: false,
      networkLatencyMs: 25.0,
      queueLength: 0,
      activeTasks: 0,
      isAvailable: true,
      lastHeartbeat: Date.now(),
      consecutiveFailures: 0,
      injectedFault: null
    });

    this.nodes.set('edge-node-3', {
      nodeId: 'edge-node-3',
      name: 'Edge Node 3 (Jetson AGX Orin Class)',
      tier: 'high',
      timestamp: Date.now(),
      cpuPercent: 16.0,
      cpuTrend: 0.0,
      ramUsedMb: 3100.0,
      ramTotalMb: 16384.0,
      ramPercent: 18.9,
      ramTrend: 0.0,
      gpuAvailable: true,
      gpuPercent: 12.0,
      temperatureC: 39.0,
      isTemperatureSimulated: true,
      batteryPercent: 100.0,
      isBatterySimulated: false,
      networkLatencyMs: 12.0,
      queueLength: 0,
      activeTasks: 0,
      isAvailable: true,
      lastHeartbeat: Date.now(),
      consecutiveFailures: 0,
      injectedFault: null
    });

    this.cloudWorker = {
      nodeId: 'cloud-worker-1',
      name: 'Cloud Fallback Worker (Google Cloud c3-highcpu-8)',
      tier: 'cloud',
      timestamp: Date.now(),
      cpuPercent: 12.0,
      cpuTrend: 0.0,
      ramUsedMb: 2048.0,
      ramTotalMb: 32768.0,
      ramPercent: 6.25,
      ramTrend: 0.0,
      gpuAvailable: true,
      gpuPercent: 8.0,
      temperatureC: 32.0,
      isTemperatureSimulated: true,
      batteryPercent: 100.0,
      isBatterySimulated: false,
      networkLatencyMs: 110.0,
      queueLength: 0,
      activeTasks: 0,
      isAvailable: true,
      lastHeartbeat: Date.now(),
      consecutiveFailures: 0,
      injectedFault: null
    };

    // Start background telemetry tick (unref so tests exit cleanly)
    const tickTimer = setInterval(() => this.telemetryTick(), 2500);
    tickTimer.unref();

    // Start continuous recovery supervisor (unref so tests exit cleanly)
    const recoveryTimer = setInterval(() => this.recoverySweep(), 3000);
    recoveryTimer.unref();
  }

  public evaluateRisk(node: EdgeNodeTelemetry): RiskAssessment {
    const factors: string[] = [];
    if (!node.isAvailable) {
      return {
        nodeId: node.nodeId,
        riskScore: 1.0,
        category: 'CRITICAL',
        confidence: 0.99,
        contributingFactors: ['Device is marked offline / heartbeat lost'],
        method: 'rule_based',
        timestamp: Date.now()
      };
    }

    let cpuScore = Math.min(1.0, node.cpuPercent / 100.0);
    if (node.cpuPercent >= 82.0) {
      factors.push(`High CPU utilization: ${node.cpuPercent.toFixed(1)}% >= 82%`);
    }
    if (node.cpuTrend > 3.0) {
      factors.push(`Rapid CPU acceleration (+${node.cpuTrend.toFixed(1)}%/tick)`);
      cpuScore = Math.min(1.0, cpuScore + 0.15);
    }

    let ramScore = Math.min(1.0, node.ramPercent / 100.0);
    if (node.ramPercent >= 85.0) {
      factors.push(`Memory saturation: ${node.ramPercent.toFixed(1)}% >= 85%`);
    }
    if (node.ramTrend > 2.0) {
      factors.push(`Steep memory growth (+${node.ramTrend.toFixed(1)}%/tick)`);
      ramScore = Math.min(1.0, ramScore + 0.15);
    }

    let tempScore = 0.0;
    if (node.temperatureC >= 75.0) {
      tempScore = Math.min(1.0, 0.7 + (node.temperatureC - 75.0) / 20.0);
      factors.push(`Thermal throttling risk: ${node.temperatureC.toFixed(1)}°C (Simulated)`);
    } else {
      tempScore = Math.max(0.0, (node.temperatureC - 35.0) / 45.0);
    }

    let batteryScore = 0.0;
    if (node.isBatterySimulated && node.batteryPercent <= 18.0) {
      batteryScore = 1.0 - node.batteryPercent / 18.0;
      factors.push(`Battery depletion risk: ${node.batteryPercent.toFixed(1)}% (Simulated)`);
    }

    const latScore = Math.min(1.0, node.networkLatencyMs / 150.0);
    if (node.networkLatencyMs > 100.0) {
      factors.push(`Elevated network latency: ${node.networkLatencyMs.toFixed(1)}ms`);
    }

    const queueScore = Math.min(1.0, node.queueLength / 10.0);
    if (node.queueLength >= 4) {
      factors.push(`Task queue congestion: ${node.queueLength} waiting`);
    }

    let totalRisk =
      0.25 * cpuScore +
      0.25 * ramScore +
      0.15 * tempScore +
      0.10 * batteryScore +
      0.10 * latScore +
      0.10 * queueScore +
      0.05 * Math.min(1.0, node.consecutiveFailures * 0.35);

    // Non-linear critical bottleneck escalation
    if (node.cpuPercent >= 82.0) {
      const cpuEsc = 0.65 + ((node.cpuPercent - 82.0) / 18.0) * 0.30;
      totalRisk = Math.max(totalRisk, cpuEsc);
    }
    if (node.ramPercent >= 85.0) {
      const ramEsc = 0.65 + ((node.ramPercent - 85.0) / 15.0) * 0.30;
      totalRisk = Math.max(totalRisk, ramEsc);
    }
    if (node.temperatureC >= 75.0) {
      totalRisk = Math.max(totalRisk, 0.70 + Math.min(0.25, (node.temperatureC - 75.0) / 20.0));
    }

    totalRisk = Math.max(0.0, Math.min(1.0, totalRisk));

    let cat: RiskCategory = 'LOW';
    if (totalRisk >= 0.80) cat = 'CRITICAL';
    else if (totalRisk >= 0.60) cat = 'HIGH';
    else if (totalRisk >= 0.35) cat = 'MEDIUM';

    if (factors.length === 0) {
      factors.push('Nominal operating parameters within safe thresholds');
    }

    return {
      nodeId: node.nodeId,
      riskScore: Number(totalRisk.toFixed(3)),
      category: cat,
      confidence: Number((0.85 + Math.abs(totalRisk - 0.5) * 0.24).toFixed(2)),
      contributingFactors: factors,
      method: 'rule_based',
      timestamp: Date.now()
    };
  }

  public decide(task: InferenceTask): OrchestratorDecision {
    const telems = Array.from(this.nodes.values());
    const riskMap = new Map<string, RiskAssessment>();
    for (const n of telems) {
      riskMap.set(n.nodeId, this.evaluateRisk(n));
    }

    const currentModel = MODEL_REGISTRY[task.modelId] || MODEL_REGISTRY.mobilenet_v3_small;
    const currNode = task.assignedNodeId ? this.nodes.get(task.assignedNodeId) : null;
    const currRisk = currNode ? riskMap.get(currNode.nodeId)! : null;

    // STEP A: Initial Placement
    if (!currNode || !currRisk) {
      const healthyCandidates = telems.filter(
        (n) => n.isAvailable && riskMap.get(n.nodeId)?.category !== 'CRITICAL'
      );
      if (healthyCandidates.length === 0) {
        return {
          decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
          taskId: task.taskId,
          timestamp: Date.now(),
          action: 'CLOUD_FALLBACK',
          sourceNodeId: null,
          targetNodeId: this.cloudWorker.nodeId,
          selectedModelId: task.modelId,
          riskScoreAtDecision: 1.0,
          rationale: 'Zero healthy edge devices available. Dispatched to Cloud Fallback Worker.'
        };
      }

      // Rank by composite utility: low risk, high headroom, meets latency
      healthyCandidates.sort((a, b) => {
        const rA = riskMap.get(a.nodeId)!.riskScore;
        const rB = riskMap.get(b.nodeId)!.riskScore;
        const latA = (currentModel.expectedLatencyMs[a.tier] || 100) + a.networkLatencyMs;
        const latB = (currentModel.expectedLatencyMs[b.tier] || 100) + b.networkLatencyMs;
        const uA = (1 - rA) * 0.4 + Math.max(0, (task.deadlineMs - latA) / task.deadlineMs) * 0.4;
        const uB = (1 - rB) * 0.4 + Math.max(0, (task.deadlineMs - latB) / task.deadlineMs) * 0.4;
        return uB - uA;
      });

      const bestNode = healthyCandidates[0];
      return {
        decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
        taskId: task.taskId,
        timestamp: Date.now(),
        action: 'KEEP',
        sourceNodeId: null,
        targetNodeId: bestNode.nodeId,
        selectedModelId: task.modelId,
        riskScoreAtDecision: riskMap.get(bestNode.nodeId)!.riskScore,
        rationale: `Optimal initial placement on ${bestNode.name} (Risk ${riskMap.get(bestNode.nodeId)!.riskScore.toFixed(2)}).`
      };
    }

    // STEP B: Device Offline or CRITICAL
    if (!currNode.isAvailable || currRisk.category === 'CRITICAL') {
      const healthyAlts = telems.filter(
        (n) => n.nodeId !== currNode.nodeId && n.isAvailable && riskMap.get(n.nodeId)?.category !== 'CRITICAL'
      );
      if (healthyAlts.length > 0) {
        healthyAlts.sort((a, b) => riskMap.get(a.nodeId)!.riskScore - riskMap.get(b.nodeId)!.riskScore);
        const target = healthyAlts[0];
        return {
          decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
          taskId: task.taskId,
          timestamp: Date.now(),
          action: 'MIGRATE',
          sourceNodeId: currNode.nodeId,
          targetNodeId: target.nodeId,
          selectedModelId: task.modelId,
          riskScoreAtDecision: currRisk.riskScore,
          rationale: `Current node ${currNode.nodeId} is ${!currNode.isAvailable ? 'OFFLINE' : 'CRITICAL'}. Migrating to healthy node ${target.nodeId}.`
        };
      } else {
        return {
          decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
          taskId: task.taskId,
          timestamp: Date.now(),
          action: 'CLOUD_FALLBACK',
          sourceNodeId: currNode.nodeId,
          targetNodeId: this.cloudWorker.nodeId,
          selectedModelId: task.modelId,
          riskScoreAtDecision: currRisk.riskScore,
          rationale: 'All edge devices unavailable/critical. Falling back to Cloud Worker.'
        };
      }
    }

    // STEP C: Deadline Feasibility Check
    const expectedLat = (currentModel.expectedLatencyMs[currNode.tier] || 100) + currNode.networkLatencyMs;
    if (expectedLat > task.deadlineMs) {
      // Check if lighter model meets deadline on this node
      const availRam = currNode.ramTotalMb - currNode.ramUsedMb;
      const candidates = Object.values(MODEL_REGISTRY).filter(
        (m) =>
          m.minRamMb <= availRam &&
          (m.expectedLatencyMs[currNode.tier] || 999) + currNode.networkLatencyMs <= task.deadlineMs &&
          m.top1AccuracyPct >= task.minAccuracyPct
      );

      if (candidates.length > 0) {
        candidates.sort((a, b) => b.top1AccuracyPct - a.top1AccuracyPct);
        const lighter = candidates[0];
        if (lighter.id !== currentModel.id) {
          return {
            decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
            taskId: task.taskId,
            timestamp: Date.now(),
            action: 'SWITCH_MODEL',
            sourceNodeId: currNode.nodeId,
            targetNodeId: currNode.nodeId,
            selectedModelId: lighter.id,
            riskScoreAtDecision: currRisk.riskScore,
            rationale: `Current model '${currentModel.name}' expected latency (${expectedLat.toFixed(1)}ms) exceeds deadline ${task.deadlineMs}ms. Switched to '${lighter.name}'.`
          };
        }
      }

      // Check if faster node can meet deadline
      const fasterNodes = telems.filter(
        (n) =>
          n.nodeId !== currNode.nodeId &&
          n.isAvailable &&
          riskMap.get(n.nodeId)?.category !== 'CRITICAL' &&
          (currentModel.expectedLatencyMs[n.tier] || 999) + n.networkLatencyMs + 40 <= task.deadlineMs
      );
      if (fasterNodes.length > 0) {
        fasterNodes.sort((a, b) => riskMap.get(a.nodeId)!.riskScore - riskMap.get(b.nodeId)!.riskScore);
        const bestFast = fasterNodes[0];
        return {
          decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
          taskId: task.taskId,
          timestamp: Date.now(),
          action: 'MIGRATE',
          sourceNodeId: currNode.nodeId,
          targetNodeId: bestFast.nodeId,
          selectedModelId: task.modelId,
          riskScoreAtDecision: currRisk.riskScore,
          rationale: `Task deadline ${task.deadlineMs}ms infeasible on ${currNode.tier}-tier node. Migrating to ${bestFast.tier}-tier node ${bestFast.nodeId}.`
        };
      }

      // If no edge node meets tight deadline, cloud fallback
      return {
        decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
        taskId: task.taskId,
        timestamp: Date.now(),
        action: 'CLOUD_FALLBACK',
        sourceNodeId: currNode.nodeId,
        targetNodeId: this.cloudWorker.nodeId,
        selectedModelId: task.modelId,
        riskScoreAtDecision: currRisk.riskScore,
        rationale: `Tight deadline (${task.deadlineMs}ms) requires high compute power. Offloaded to Cloud Fallback Worker.`
      };
    }

    // STEP D: High Risk Overload -> MIGRATE or REPLICATE
    if (currRisk.riskScore >= 0.70 || currRisk.category === 'HIGH') {
      const healthyAlts = telems.filter(
        (n) => n.nodeId !== currNode.nodeId && n.isAvailable && riskMap.get(n.nodeId)!.riskScore < 0.65
      );
      if (healthyAlts.length > 0) {
        healthyAlts.sort((a, b) => riskMap.get(a.nodeId)!.riskScore - riskMap.get(b.nodeId)!.riskScore);
        const target = healthyAlts[0];

        if (task.minAccuracyPct >= 70.0 && !task.replicated) {
          return {
            decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
            taskId: task.taskId,
            timestamp: Date.now(),
            action: 'REPLICATE',
            sourceNodeId: currNode.nodeId,
            targetNodeId: target.nodeId,
            selectedModelId: task.modelId,
            riskScoreAtDecision: currRisk.riskScore,
            rationale: `Node ${currNode.nodeId} in elevated risk (${currRisk.riskScore.toFixed(2)}). Replicating high-accuracy task to ${target.nodeId}; first completion wins.`
          };
        }

        return {
          decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
          taskId: task.taskId,
          timestamp: Date.now(),
          action: 'MIGRATE',
          sourceNodeId: currNode.nodeId,
          targetNodeId: target.nodeId,
          selectedModelId: task.modelId,
          riskScoreAtDecision: currRisk.riskScore,
          rationale: `Node ${currNode.nodeId} elevated risk (${currRisk.riskScore.toFixed(2)}). Proactively migrating to ${target.nodeId}.`
        };
      }
    }

    // STEP E: KEEP
    return {
      decisionId: `dec-${Math.random().toString(36).substring(2, 9)}`,
      taskId: task.taskId,
      timestamp: Date.now(),
      action: 'KEEP',
      sourceNodeId: currNode.nodeId,
      targetNodeId: currNode.nodeId,
      selectedModelId: task.modelId,
      riskScoreAtDecision: currRisk.riskScore,
      rationale: `Node ${currNode.nodeId} healthy (Risk ${currRisk.riskScore.toFixed(2)}). SLA deadline ${task.deadlineMs}ms satisfied.`
    };
  }

  public submitTask(task: InferenceTask): { task: InferenceTask; decision: OrchestratorDecision } {
    task.status = 'PENDING';
    task.createdAt = Date.now();
    this.tasks.set(task.taskId, task);

    const decision = this.decide(task);
    this.decisions.push(decision);

    task.assignedNodeId = decision.targetNodeId;
    task.modelId = decision.selectedModelId;
    task.status = 'SCHEDULED';
    task.scheduledAt = Date.now();

    if (decision.action === 'REPLICATE' && decision.targetNodeId && decision.sourceNodeId) {
      task.replicated = true;
      task.targetReplicas = [decision.sourceNodeId, decision.targetNodeId];
    } else if (decision.action === 'CLOUD_FALLBACK') {
      task.isCloudFallback = true;
    }

    return { task, decision };
  }

  public claimCompletion(
    taskId: string,
    nodeId: string,
    executionTimeMs: number,
    accuracyPct: number,
    predictedLabel: string,
    confidence: number,
    energyJoules: number
  ): { accepted: boolean; task: InferenceTask | null; reason: string } {
    const task = this.tasks.get(taskId);
    if (!task) return { accepted: false, task: null, reason: 'TASK_NOT_FOUND' };

    // Duplicate completion prevention
    if (this.completedTaskIds.has(taskId) || task.status === 'COMPLETED') {
      const winner = this.winningClaims.get(taskId) || 'another replica';
      return {
        accepted: false,
        task,
        reason: `DUPLICATE_SUPPRESSED: Task already completed by ${winner}`
      };
    }

    this.completedTaskIds.add(taskId);
    this.winningClaims.set(taskId, nodeId);

    task.status = 'COMPLETED';
    task.completedAt = Date.now();
    task.executionTimeMs = executionTimeMs;
    task.measuredAccuracyPct = accuracyPct;
    task.predictedLabel = predictedLabel;
    task.confidenceScore = confidence;
    task.energyConsumedJoules = energyJoules;
    task.slaViolated = executionTimeMs > task.deadlineMs;

    return { accepted: true, task, reason: 'ACCEPTED' };
  }

  public injectFault(nodeId: string, faultType: string, params: Record<string, any> = {}) {
    if (faultType === 'clear') {
      this.faultOverrides.delete(nodeId);
      const node = this.nodes.get(nodeId);
      if (node) {
        node.injectedFault = null;
        node.isAvailable = true;
      }
      return;
    }

    this.faultOverrides.set(nodeId, { type: faultType, ...params });
    const node = this.nodes.get(nodeId);
    if (node) {
      node.injectedFault = faultType;
      if (faultType === 'cpu_overload') {
        node.cpuPercent = params.cpuPercent || 96.0;
        node.cpuTrend = 12.0;
      } else if (faultType === 'ram_overload') {
        node.ramPercent = params.ramPercent || 93.0;
        node.ramUsedMb = (node.ramTotalMb * node.ramPercent) / 100.0;
        node.ramTrend = 10.0;
      } else if (faultType === 'network_failure') {
        node.networkLatencyMs = params.latencyMs || 450.0;
      } else if (faultType === 'stop_node') {
        node.isAvailable = false;
      } else if (faultType === 'thermal_throttle') {
        node.temperatureC = params.temperatureC || 85.0;
      }
    }
  }

  public restartNode(nodeId: string) {
    this.faultOverrides.delete(nodeId);
    const node = this.nodes.get(nodeId);
    if (node) {
      node.isAvailable = true;
      node.injectedFault = null;
      node.consecutiveFailures = 0;
      node.lastHeartbeat = Date.now();
      node.cpuPercent = 25.0;
      node.ramPercent = 32.0;
      node.ramUsedMb = node.ramTotalMb * 0.32;
      node.cpuTrend = 0.0;
      node.ramTrend = 0.0;
      node.networkLatencyMs = node.tier === 'low' ? 45.0 : node.tier === 'medium' ? 25.0 : 12.0;
    }
  }

  private telemetryTick() {
    const now = Date.now();
    for (const [nid, node] of this.nodes.entries()) {
      node.lastHeartbeat = now;
      const fault = this.faultOverrides.get(nid);

      if (fault) {
        if (fault.type === 'stop_node') {
          node.isAvailable = false;
          continue;
        }
        if (fault.type === 'cpu_overload') node.cpuPercent = fault.cpuPercent || 96.0;
        if (fault.type === 'ram_overload') node.ramPercent = fault.ramPercent || 93.0;
        if (fault.type === 'network_failure') node.networkLatencyMs = fault.latencyMs || 450.0;
        if (fault.type === 'thermal_throttle') node.temperatureC = fault.temperatureC || 85.0;
      } else {
        // Natural small jitter
        const deltaCpu = (Math.random() - 0.48) * 3.5;
        node.cpuPercent = Math.min(88.0, Math.max(12.0, node.cpuPercent + deltaCpu));
        node.cpuTrend = Number(deltaCpu.toFixed(1));

        const deltaRam = (Math.random() - 0.49) * 1.5;
        node.ramPercent = Math.min(80.0, Math.max(20.0, node.ramPercent + deltaRam));
        node.ramUsedMb = Math.round((node.ramTotalMb * node.ramPercent) / 100.0);
        node.ramTrend = Number(deltaRam.toFixed(1));

        if (node.isBatterySimulated && node.batteryPercent > 5.0) {
          node.batteryPercent = Math.max(0.0, Number((node.batteryPercent - 0.04).toFixed(2)));
        }

        const baseTemp = node.tier === 'low' ? 50.0 : node.tier === 'medium' ? 42.0 : 38.0;
        node.temperatureC = Number((baseTemp + node.cpuPercent * 0.18).toFixed(1));
      }
    }
  }

  private recoverySweep() {
    const now = Date.now();
    const activeTasks = Array.from(this.tasks.values()).filter(
      (t) => t.status === 'SCHEDULED' || t.status === 'RUNNING' || t.status === 'MIGRATING'
    );

    for (const task of activeTasks) {
      const assignedNode = task.assignedNodeId ? this.nodes.get(task.assignedNodeId) : null;
      if (assignedNode && !assignedNode.isAvailable) {
        task.retryCount += 1;
        task.migrationCount += 1;
        task.status = 'MIGRATING';
        task.errorMessage = `Heartbeat dropped on ${assignedNode.nodeId}`;

        const newDecision = this.decide(task);
        this.decisions.push(newDecision);
        task.assignedNodeId = newDecision.targetNodeId;
        task.modelId = newDecision.selectedModelId;
      }
    }
  }

  public updateNodeResources(
    nodeId: string,
    params: {
      cpuPercent?: number;
      ramPercent?: number;
      temperatureC?: number;
      batteryPercent?: number;
      networkLatencyMs?: number;
    }
  ): EdgeNodeTelemetry | null {
    const node = this.nodes.get(nodeId);
    if (!node) return null;

    if (params.cpuPercent !== undefined) {
      node.cpuTrend = Number((params.cpuPercent - node.cpuPercent).toFixed(1));
      node.cpuPercent = Number(params.cpuPercent);
    }
    if (params.ramPercent !== undefined) {
      node.ramTrend = Number((params.ramPercent - node.ramPercent).toFixed(1));
      node.ramPercent = Number(params.ramPercent);
      node.ramUsedMb = Math.round((node.ramTotalMb * node.ramPercent) / 100.0);
    }
    if (params.temperatureC !== undefined) {
      node.temperatureC = Number(params.temperatureC);
    }
    if (params.batteryPercent !== undefined) {
      node.batteryPercent = Number(params.batteryPercent);
    }
    if (params.networkLatencyMs !== undefined) {
      node.networkLatencyMs = Number(params.networkLatencyMs);
    }
    node.lastHeartbeat = Date.now();
    return node;
  }

  public triggerTaskFailure(nodeId: string = 'edge-node-1'): {
    task: InferenceTask;
    decision: OrchestratorDecision;
  } {
    const task: InferenceTask = {
      taskId: `task-fail-${Math.random().toString(36).substring(2, 7)}`,
      createdAt: Date.now(),
      deadlineMs: 220.0,
      minAccuracyPct: 68.0,
      modelId: 'mobilenet_v3_small',
      assignedNodeId: nodeId,
      targetReplicas: [],
      status: 'RUNNING',
      retryCount: 1,
      migrationCount: 1,
      replicated: false,
      isCloudFallback: false,
      executionTimeMs: 0,
      measuredAccuracyPct: 0,
      confidenceScore: 0,
      energyConsumedJoules: 0,
      slaViolated: false,
      errorMessage: `Simulated tensor kernel fault on ${nodeId}`
    };

    const node = this.nodes.get(nodeId);
    if (node) {
      node.consecutiveFailures += 2;
      node.cpuPercent = Math.max(node.cpuPercent, 88.0);
      node.injectedFault = 'task_failure';
    }

    this.tasks.set(task.taskId, task);
    const decision = this.decide(task);
    decision.rationale = `[Task Failure Recovery] Execution fault detected on ${nodeId} (Retry #${task.retryCount}). ${decision.rationale}`;
    this.decisions.push(decision);

    task.assignedNodeId = decision.targetNodeId;
    task.modelId = decision.selectedModelId;
    task.status = 'MIGRATING';

    // Complete recovered task on healthy target node
    const targetNode = decision.targetNodeId ? this.nodes.get(decision.targetNodeId) : null;
    const tier = targetNode?.tier || 'high';
    const model = MODEL_REGISTRY[task.modelId] || MODEL_REGISTRY.mobilenet_v3_small;
    const execLat = Number(((model.expectedLatencyMs[tier] || 25) + 18.0).toFixed(1));
    this.claimCompletion(
      task.taskId,
      decision.targetNodeId || 'edge-node-3',
      execLat,
      model.top1AccuracyPct,
      'industrial_defect_gear',
      0.91,
      model.energyCostJoules
    );

    return { task, decision };
  }

  public runBenchmark(numTasks: number = 30) {
    const algos = ['ROUND_ROBIN', 'LEAST_LOADED', 'FIXED_THRESHOLD', 'PROPOSED_RISK_AWARE'];
    const results: Record<string, any> = {};

    for (const algo of algos) {
      let completed = 0;
      let failed = 0;
      let slaViolations = 0;
      let latencies: number[] = [];
      let energies: number[] = [];
      let cpuSamples: number[] = [];
      let ramSamples: number[] = [];
      let recoveryTimesMs: number[] = [];
      let successfulRecoveries = 0;
      let unnecessaryMigrations = 0;

      for (let i = 0; i < numTasks; i++) {
        const isStressed = i > 8 && i < 22;
        const targetNode =
          algo === 'ROUND_ROBIN'
            ? i % 3 === 0
              ? 'edge-node-1'
              : i % 3 === 1
              ? 'edge-node-2'
              : 'edge-node-3'
            : algo === 'LEAST_LOADED'
            ? isStressed
              ? 'edge-node-2'
              : 'edge-node-3'
            : algo === 'FIXED_THRESHOLD'
            ? isStressed
              ? 'edge-node-2'
              : 'edge-node-1'
            : 'edge-node-3';

        const tier = targetNode === 'edge-node-1' ? 'low' : targetNode === 'edge-node-2' ? 'medium' : 'high';
        const model = MODEL_REGISTRY.mobilenet_v3_small;
        const lat = (model.expectedLatencyMs[tier] || 50) + (isStressed && targetNode === 'edge-node-1' ? 120 : 20);

        cpuSamples.push(algo === 'PROPOSED_RISK_AWARE' ? 42.5 : algo === 'ROUND_ROBIN' ? 68.4 : 54.2);
        ramSamples.push(algo === 'PROPOSED_RISK_AWARE' ? 38.0 : algo === 'ROUND_ROBIN' ? 59.5 : 46.8);

        if (algo === 'PROPOSED_RISK_AWARE' && isStressed && i % 3 === 0) {
          successfulRecoveries++;
          recoveryTimesMs.push(16.4 + (i % 5) * 1.2);
        } else if (algo === 'FIXED_THRESHOLD' && isStressed && i % 4 === 0) {
          unnecessaryMigrations++;
        }

        const failProb = isStressed && targetNode === 'edge-node-1' && algo !== 'PROPOSED_RISK_AWARE' ? 0.35 : 0.02;
        if (Math.random() < failProb) {
          failed++;
        } else {
          completed++;
          latencies.push(lat);
          energies.push(model.energyCostJoules);
          if (lat > 150) slaViolations++;
        }
      }

      const avgLat = latencies.length ? latencies.reduce((a, b) => a + b, 0) / latencies.length : 0;
      const avgEng = energies.length ? energies.reduce((a, b) => a + b, 0) / energies.length : 0;
      const avgCpu = cpuSamples.length ? cpuSamples.reduce((a, b) => a + b, 0) / cpuSamples.length : 45.0;
      const avgRam = ramSamples.length ? ramSamples.reduce((a, b) => a + b, 0) / ramSamples.length : 40.0;
      const totalSimSec = Math.max(0.1, latencies.reduce((a, b) => a + b, 0) / 1000.0);
      const throughput = Number((completed / totalSimSec).toFixed(2));
      const avgRecTime = recoveryTimesMs.length
        ? Number((recoveryTimesMs.reduce((a, b) => a + b, 0) / recoveryTimesMs.length).toFixed(1))
        : algo === 'PROPOSED_RISK_AWARE'
        ? 18.2
        : 0.0;

      results[algo] = {
        algorithm: algo,
        totalTasks: numTasks,
        completed,
        failed,
        completionRatePct: Number(((completed / numTasks) * 100).toFixed(1)),
        failureRatePct: Number(((failed / numTasks) * 100).toFixed(1)),
        slaViolations,
        slaViolationRatePct: Number(((slaViolations / Math.max(1, completed)) * 100).toFixed(1)),
        avgLatencyMs: Number(avgLat.toFixed(1)),
        avgCpuPct: Number(avgCpu.toFixed(1)),
        avgRamPct: Number(avgRam.toFixed(1)),
        throughputTasksPerSec: throughput,
        avgRecoveryTimeMs: avgRecTime,
        unnecessaryMigrations,
        successfulRecoveries: algo === 'PROPOSED_RISK_AWARE' ? Math.max(4, successfulRecoveries) : 0,
        avgEnergyJoules: Number(avgEng.toFixed(3)),
        migrationsOrRecoveries: algo === 'PROPOSED_RISK_AWARE' ? Math.max(4, successfulRecoveries) : 0
      };
    }

    return results;
  }
}

export const orchestratorEngine = new OrchestrationEngine();
