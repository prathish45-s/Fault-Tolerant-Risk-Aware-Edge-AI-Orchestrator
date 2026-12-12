# Fault-Tolerant Risk-Aware Edge-AI Orchestrator

This repository contains a FastAPI/Python orchestration prototype and a React/TypeScript dashboard.

## Start the Python system

```bash
cd edge-ai-orchestrator
pip install -r requirements.txt
uvicorn orchestrator.api.app:app --host 0.0.0.0 --port 8000
```

## Start Docker services

```bash
cd edge-ai-orchestrator
docker compose up --build
```

## Start the React dashboard

```bash
npm install --legacy-peer-deps
npm run dev
```

Set `PYTHON_ORCHESTRATOR_URL` for a non-local FastAPI host.

See [edge-ai-orchestrator/README.md](edge-ai-orchestrator/README.md) and [docs/](docs/) for architecture, measurements, experiment, API, and reproducibility information.
