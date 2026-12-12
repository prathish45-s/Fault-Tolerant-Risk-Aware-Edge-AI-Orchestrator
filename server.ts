import express from 'express';
import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { handleGeminiChat, analyzeFleetTelemetry } from './src/server/gemini_service.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const PORT = parseInt(process.env.PORT || '3000', 10);

  app.use(express.json({ limit: '10mb' }));

  const pythonOrchestratorUrl = process.env.PYTHON_ORCHESTRATOR_URL || 'http://127.0.0.1:8000';
  const proxyMap: Record<string, string> = {
    '/api/orchestrator/state': '/state',
    '/api/orchestrator/tasks/submit': '/tasks/submit',
    '/api/orchestrator/tasks/claim': '/tasks/result',
    '/api/orchestrator/fault': '/fault',
    '/api/orchestrator/restart-node': '/restart-node',
    '/api/orchestrator/node-resources': '/node-resources',
    '/api/orchestrator/benchmark': '/benchmark',
    '/api/orchestrator/trigger-task-failure': '/trigger-task-failure',
  };

  app.all(Object.keys(proxyMap), async (req, res) => {
    const targetPath = proxyMap[req.path];
    try {
      const response = await fetch(`${pythonOrchestratorUrl}${targetPath}`, {
        method: req.method,
        headers: { 'Content-Type': 'application/json' },
        body: req.method === 'GET' ? undefined : JSON.stringify(req.body || {}),
      });
      const text = await response.text();
      res.status(response.status);
      res.type('application/json').send(text);
    } catch (error: any) {
      res.status(502).json({ error: `Python orchestrator unavailable: ${error.message || String(error)}` });
    }
  });

  app.get('/api/health', (req, res) => {
    res.json({ status: 'healthy', timestamp: Date.now() });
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
