# Reproducibility

1. Start Docker Compose:

```bash
cd edge-ai-orchestrator
docker compose up --build
```

2. Verify `http://localhost:8000/health`.
3. Start the React dashboard:

```bash
npm install --legacy-peer-deps
npm run dev
```

Set `PYTHON_ORCHESTRATOR_URL=http://127.0.0.1:8000` when the Node server runs outside Docker.

Model weights are obtained through torchvision. A network-free host must provide a cached torchvision weight bundle. Dataset IDs and fixed train/validation/test splits must be recorded with each experiment.
