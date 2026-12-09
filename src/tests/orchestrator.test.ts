import test from 'node:test';
import assert from 'node:assert/strict';
import {
  OrchestrationEngine,
  InferenceTask,
  MODEL_REGISTRY
} from '../server/orchestrator_engine.ts';

test('Orchestrator: Evaluates healthy node with LOW risk', () => {
  const engine = new OrchestrationEngine();
  const node = engine.nodes.get('edge-node-2')!;
  node.cpuPercent = 20.0;
  node.ramPercent = 30.0;
  node.temperatureC = 42.0;

  const risk = engine.evaluateRisk(node);
  assert.equal(risk.category, 'LOW');
  assert.ok(risk.riskScore < 0.35);
  assert.ok(risk.confidence >= 0.70);
});

test('Orchestrator: Escalates to HIGH/CRITICAL on severe CPU overload', () => {
  const engine = new OrchestrationEngine();
  const node = engine.nodes.get('edge-node-1')!;
  node.cpuPercent = 95.0;
  node.cpuTrend = 12.0;

  const risk = engine.evaluateRisk(node);
  assert.ok(risk.riskScore >= 0.70);
  assert.ok(['HIGH', 'CRITICAL'].includes(risk.category));
  assert.ok(risk.contributingFactors.some((f) => f.includes('CPU')));
});

test('Orchestrator: Autonomous migration when assigned node is stopped', () => {
  const engine = new OrchestrationEngine();
  const task: InferenceTask = {
    taskId: 'task-test-mig-01',
    createdAt: Date.now(),
    deadlineMs: 300.0,
    minAccuracyPct: 60.0,
    modelId: 'mobilenet_v3_small',
    assignedNodeId: 'edge-node-1',
    targetReplicas: [],
    status: 'RUNNING',
    retryCount: 0,
    migrationCount: 0,
    replicated: false,
    isCloudFallback: false,
    executionTimeMs: 0,
    measuredAccuracyPct: 0,
    confidenceScore: 0,
    energyConsumedJoules: 0,
    slaViolated: false
  };

  // Stop edge-node-1
  engine.injectFault('edge-node-1', 'stop_node');

  const decision = engine.decide(task);
  assert.equal(decision.action, 'MIGRATE');
  assert.notEqual(decision.targetNodeId, 'edge-node-1');
  assert.ok(decision.rationale.includes('Migrating to healthy node'));
});

test('Orchestrator: Model switching triggers when model expected latency exceeds deadline', () => {
  const engine = new OrchestrationEngine();
  // ResNet-18 on low tier is ~320ms. Deadline is 140ms.
  // MobileNetV3-Small on low tier is ~75ms with 67.4% accuracy!
  const task: InferenceTask = {
    taskId: 'task-test-switch-01',
    createdAt: Date.now(),
    deadlineMs: 140.0,
    minAccuracyPct: 65.0,
    modelId: 'resnet18',
    assignedNodeId: 'edge-node-1',
    targetReplicas: [],
    status: 'SCHEDULED',
    retryCount: 0,
    migrationCount: 0,
    replicated: false,
    isCloudFallback: false,
    executionTimeMs: 0,
    measuredAccuracyPct: 0,
    confidenceScore: 0,
    energyConsumedJoules: 0,
    slaViolated: false
  };

  const decision = engine.decide(task);
  assert.ok(['SWITCH_MODEL', 'MIGRATE'].includes(decision.action));
  if (decision.action === 'SWITCH_MODEL') {
    assert.equal(decision.selectedModelId, 'mobilenet_v3_small');
  }
});

test('Orchestrator: Cloud fallback when all edge devices are offline', () => {
  const engine = new OrchestrationEngine();
  engine.injectFault('edge-node-1', 'stop_node');
  engine.injectFault('edge-node-2', 'stop_node');
  engine.injectFault('edge-node-3', 'stop_node');

  const task: InferenceTask = {
    taskId: 'task-test-cloud-01',
    createdAt: Date.now(),
    deadlineMs: 200.0,
    minAccuracyPct: 65.0,
    modelId: 'mobilenet_v3_small',
    assignedNodeId: null,
    targetReplicas: [],
    status: 'PENDING',
    retryCount: 0,
    migrationCount: 0,
    replicated: false,
    isCloudFallback: false,
    executionTimeMs: 0,
    measuredAccuracyPct: 0,
    confidenceScore: 0,
    energyConsumedJoules: 0,
    slaViolated: false
  };

  const decision = engine.decide(task);
  assert.equal(decision.action, 'CLOUD_FALLBACK');
  assert.equal(decision.targetNodeId, 'cloud-worker-1');
});

test('Orchestrator: Thread-safe duplicate suppression for replicated tasks', () => {
  const engine = new OrchestrationEngine();
  const task: InferenceTask = {
    taskId: 'task-test-repl-01',
    createdAt: Date.now(),
    deadlineMs: 200.0,
    minAccuracyPct: 75.0,
    modelId: 'mobilenet_v3_small',
    assignedNodeId: 'edge-node-2',
    targetReplicas: ['edge-node-2', 'edge-node-3'],
    status: 'SCHEDULED',
    retryCount: 0,
    migrationCount: 0,
    replicated: true,
    isCloudFallback: false,
    executionTimeMs: 0,
    measuredAccuracyPct: 0,
    confidenceScore: 0,
    energyConsumedJoules: 0,
    slaViolated: false
  };
  engine.tasks.set(task.taskId, task);

  // Replica 1 claims first
  const claim1 = engine.claimCompletion(task.taskId, 'edge-node-2', 45.0, 72.0, 'drone_surveillance', 0.94, 0.4);
  assert.equal(claim1.accepted, true);
  assert.equal(claim1.reason, 'ACCEPTED');

  // Replica 2 claims later
  const claim2 = engine.claimCompletion(task.taskId, 'edge-node-3', 49.0, 74.0, 'drone_surveillance', 0.96, 0.5);
  assert.equal(claim2.accepted, false);
  assert.ok(claim2.reason.includes('DUPLICATE_SUPPRESSED'));
});
