# System Architecture

React Dashboard -> Node.js compatibility gateway -> FastAPI orchestrator -> SQLite.

FastAPI owns nodes, telemetry, tasks, decisions, scheduling, risk, recovery, and experiment records. Independent Docker agents register, heartbeat, poll assigned tasks, execute inference, and return results.

## Services

- `orchestrator`: FastAPI REST API and SQLite
- `edge-node-1`: low-capacity persistent agent
- `edge-node-2`: medium-capacity persistent agent
- `edge-node-3`: high-capacity persistent agent
- `cloud-worker`: fallback persistent agent
- `dashboard`: Streamlit auxiliary dashboard
