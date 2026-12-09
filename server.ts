import express from 'express';
import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { orchestratorEngine, InferenceTask, MODEL_REGISTRY } from './src/server/orchestrator_engine.ts';
import { handleGeminiChat, analyzeFleetTelemetry } from './src/server/gemini_service.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const PORT = parseInt(process.env.PORT || '3000', 10);

  app.use(express.json({ limit: '10mb' }));

  // API Routes
  app.get('/api/health', (req, res) => {
    res.json({ status: 'healthy', timestamp: Date.now() });
  });

  // Get full cluster state (nodes, tasks, decisions, registry)
  app.get('/api/orchestrator/state', (req, res) => {
    const nodes = Array.from(orchestratorEngine.nodes.values()).map((n) => {
      const risk = orchestratorEngine.evaluateRisk(n);
      return {
        ...n,
        riskScore: risk.riskScore,
        riskCategory: risk.category,
        riskConfidence: risk.confidence,
        contributingFactors: risk.contributingFactors
      };
    });

    const cloudRisk = orchestratorEngine.evaluateRisk(orchestratorEngine.cloudWorker);
    const cloudWorker = {
      ...orchestratorEngine.cloudWorker,
      riskScore: cloudRisk.riskScore,
      riskCategory: cloudRisk.category,
      riskConfidence: cloudRisk.confidence,
      contributingFactors: cloudRisk.contributingFactors
    };

    const tasks = Array.from(orchestratorEngine.tasks.values()).slice(-40).reverse();
    const decisions = orchestratorEngine.decisions.slice(-30).reverse();

    res.json({
      nodes,
      cloudWorker,
      tasks,
      decisions,
      models: Object.values(MODEL_REGISTRY),
      summary: {
        totalNodes: nodes.length,
        healthyNodes: nodes.filter((n) => n.isAvailable && n.cpuPercent < 80.0).length,
        overloadedNodes: nodes.filter((n) => n.isAvailable && n.cpuPercent >= 80.0).length,
        failedNodes: nodes.filter((n) => !n.isAvailable).length,
        activeTasks: tasks.filter((t) => ['SCHEDULED', 'RUNNING', 'MIGRATING', 'PENDING'].includes(t.status)).length,
        completedTasks: tasks.filter((t) => t.status === 'COMPLETED').length,
        failedTasks: tasks.filter((t) => t.status === 'FAILED').length
      }
    });
  });

  // Submit AI Inference Task
  app.post('/api/orchestrator/tasks/submit', (req, res) => {
    try {
      const { deadlineMs, minAccuracyPct, modelId, sampleImageName } = req.body;
      const task: InferenceTask = {
        taskId: `task-${Math.random().toString(36).substring(2, 9)}`,
        createdAt: Date.now(),
        deadlineMs: Number(deadlineMs) || 200.0,
        minAccuracyPct: Number(minAccuracyPct) || 65.0,
        modelId: modelId || 'mobilenet_v3_small',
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

      const result = orchestratorEngine.submitTask(task);
      res.json(result);
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Claim Task Completion (with duplicate suppression for replicated tasks)
  app.post('/api/orchestrator/tasks/claim', (req, res) => {
    try {
      const { taskId, nodeId, executionTimeMs, accuracyPct, predictedLabel, confidence, energyJoules } = req.body;
      const claimResult = orchestratorEngine.claimCompletion(
        taskId,
        nodeId,
        Number(executionTimeMs) || 45.0,
        Number(accuracyPct) || 72.0,
        predictedLabel || 'autonomous_vehicle',
        Number(confidence) || 0.92,
        Number(energyJoules) || 0.45
      );
      res.json(claimResult);
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Inject or clear fault
  app.post('/api/orchestrator/fault', (req, res) => {
    try {
      const { nodeId, faultType, params } = req.body;
      orchestratorEngine.injectFault(nodeId, faultType, params);
      res.json({ success: true, nodeId, faultType });
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Restart node
  app.post('/api/orchestrator/restart-node', (req, res) => {
    try {
      const { nodeId } = req.body;
      orchestratorEngine.restartNode(nodeId);
      res.json({ success: true, nodeId });
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Update simulated device resource levels
  app.post('/api/orchestrator/node-resources', (req, res) => {
    try {
      const { nodeId, cpuPercent, ramPercent, temperatureC, batteryPercent, networkLatencyMs } = req.body;
      const updated = orchestratorEngine.updateNodeResources(nodeId, {
        cpuPercent,
        ramPercent,
        temperatureC,
        batteryPercent,
        networkLatencyMs
      });
      res.json({ success: !!updated, node: updated });
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Trigger task failure & autonomous recovery
  app.post('/api/orchestrator/trigger-task-failure', (req, res) => {
    try {
      const { nodeId } = req.body;
      const result = orchestratorEngine.triggerTaskFailure(nodeId || 'edge-node-1');
      res.json(result);
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Run benchmark comparison
  app.post('/api/orchestrator/benchmark', (req, res) => {
    try {
      const { numTasks } = req.body;
      const results = orchestratorEngine.runBenchmark(Number(numTasks) || 30);
      res.json(results);
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Gemini Multi-turn Chat
  app.post('/api/gemini/chat', async (req, res) => {
    try {
      const { messages, preferredModel, enableHighThinking } = req.body;
      const result = await handleGeminiChat(messages, preferredModel, enableHighThinking);
      res.json(result);
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Gemini Fleet Telemetry Analysis
  app.post('/api/gemini/analyze-fleet', async (req, res) => {
    try {
      const { telemetrySummary } = req.body;
      const analysis = await analyzeFleetTelemetry(telemetrySummary);
      res.json({ analysis });
    } catch (e: any) {
      res.status(500).json({ error: e.message || String(e) });
    }
  });

  // Mount Vite development middlewares in dev mode
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    // Serve static files in production
    app.use(express.static(path.resolve(__dirname, 'dist')));
    app.get('*', (req, res) => {
      res.sendFile(path.resolve(__dirname, 'dist', 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[EdgeAI Server] Listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[EdgeAI Server] Failed to start:', err);
  process.exit(1);
});
