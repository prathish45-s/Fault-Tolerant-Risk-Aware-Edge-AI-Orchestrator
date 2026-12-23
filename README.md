# Fault-Tolerant Risk-Aware Edge AI Orchestrator

A fault-tolerant, risk-aware multi-action orchestrator for continuous PyTorch image inference (`mobilenet_v3_small` and `resnet18` trained on Oxford-IIIT Pet) across heterogeneous Docker edge and cloud nodes, with real OS/container fault injection (`S1`–`S5`) and automated IBM SPSS dataset export (`validation_40` & `final_600`).

---

## Paper comparison · PreGAN+ and Risk-Aware Double DQN

Run **run_project_performance_comparison.bat** after preparing the Oxford Pet data and both classifiers. It compares only the PreGAN+ frozen Docker adaptation and Risk-Aware Double DQN in 100 matched pairs (200 test runs). Supply `--checkpoint` followed by the path to your previous `policy/ddqn.pt` to reuse the trained DDQN. Without it, 50 validation runs train a new policy first. The bundled baseline uses the authors' simulator weights. The original paper used a different testbed and online fine-tuning. It uses the same Docker stack, resets runtime state and injects faults. The output includes six graphs and SPSS/PSPP syntax in `local_runs/preganplus_vs_ddqn/ddqn200/comparison/`. See the [benchmark guide](docs/DDQN_BENCHMARK.md) for setup, architecture, statistics and reusing a trained policy.

The [upstream PreGAN+ data and audit](analysis/preganplus_reference/README.md) are separate from measured comparisons. The former simulated comparison is archived under analysis/archive/hypothetical. No measured DDQN or PreGAN+ result is claimed in this checkout.

### Keeping only the latest results

Each launcher replaces its own results after validation and graph export succeed. The paper comparison and pilot are kept separately. Copy anything you want to archive outside `local_runs` before running again. Keep personal files outside the two output folders.

To clean up timestamped folders immediately, close open SPSS files and run the following from the repository root. Future successful launches also clean up older outputs for that workflow.

```powershell
python scripts/local_runs.py --cleanup
```

The cleanup keeps a validated result for each workflow, skips folders with custom files or links and removes the old Matplotlib font cache. If only older DDQN experiments exist, it keeps the latest complete one under its original name until the first successful paper comparison. Docker's working policy, staging files and plot cache stay under the ignored `.benchmark-cache/` directory.

## Repository Layout

- `edge-ai-orchestrator/` — Core Python backend & experimentation framework:
  - `orchestrator/` — FastAPI API (`orchestrator.api.app`), task queue/SQLite persistence, baseline & risk-aware schedulers, multi-action decision engine, heartbeat monitor, recovery coordinator.
  - `edge_agents/` — Asynchronous node agents (`edge_agents.agent.node_agent`), Linux cgroup / `nvidia-smi` telemetry collectors, and real PyTorch inference engine.
  - `experiments/` — Oxford-IIIT Pet training/evaluation (`oxford_pet_evaluation.py`) and matched multi-run benchmark harness (`experiment_framework.py`).
  - `experiments/results/final_600/` — Validated 600-run research dataset (`run_metrics_long.csv`, `task_events.csv`, `recovery_events.csv`, `experiment_metadata.json`, `integrity_validation.json`).
  - `experiments/results/validation_40/` — Validated 40-run pre-flight dataset.
- `analysis/SPSS/final_200/` contains the 200-run historical subset (seeds 0–9), converter, wide CSV, dictionary and syntax. The former SPSS exports are in `analysis/archive/final_600/`.
- `analysis/SPSS/comparison/` contains six charts with Proposed measurements and separate literature context. Run `python analysis/SPSS/comparison/generate.py` to regenerate from the historical subset. For new results use the Windows export command below.

**Literature context.** Tuli, Casale and Jennings, *PreGAN+*, IEEE Transactions on Mobile Computing (2024), introduction and Fig. 11 discussion, report up to 7% shorter response time and 13.9% fewer migrations relative to their study baselines, and a 5.68% SLO violation rate on DeFog. These numbers are annotations only. The project did not run PreGAN+ on Oxford-IIIT Pet. No head-to-head performance claim follows from the two studies.
- `src/` & `server.ts` — React/TypeScript + Express frontend dashboard.
- `docs/` — Architecture notes, audit reports, and [FINAL_600_RUN_EXPERIMENT_REPORT.md](docs/FINAL_600_RUN_EXPERIMENT_REPORT.md).

---

## Prerequisites

- **Python**: 3.10–3.12 (`3.12` tested)
- **Docker Desktop / Docker Engine** with Docker Compose v2
- **NVIDIA GPU (optional, for CUDA `edge-node-3-high`)**: NVIDIA driver + NVIDIA Container Toolkit (`gpus: all` in `edge-ai-orchestrator/docker-compose.yml`)
- **Node.js 18+** (only needed if running the React dashboard)
- **IBM SPSS Statistics 26+** (optional, for executing `edge_ai_analysis.sps`; CSV/syntax export works without SPSS installed)

---

## Windows launchers

After the one-time setup below, start Docker Desktop in Linux container mode. Use Compose 2.30+ and Python 3.10–3.12. The launchers prefer the root `.venv` and otherwise use `python` on PATH. Install Node.js 22.12+ for React. Without npm, Streamlit still starts.

- Double-click **run_project.bat** for the API (8000), Streamlit (8501), four agents and optional React dashboard (first available port from 3000 to 3010).
- Double-click **run_project_200.bat** instead for the same stack plus a 200-run pilot. This requires both trained checkpoints and the test images from Step 2. It resets runtime state and injects faults, including stopping and restarting an agent. Leave the project idle during the experiment.

Both launchers rebuild and recreate project containers, interrupting any active work. Use only one at a time. They select GPU mode if `nvidia-smi` is on PATH. For CPU-only Docker, run `set EDGE_GPU=0` in Command Prompt before launching the batch file from that window. Stop services with `docker compose down` from `edge-ai-orchestrator` and close the React terminal.

The pilot runs all four project schedulers across five scenarios and seeds 0–9 with 12 tasks per run. Each successful launch replaces the `local_runs/pilot_200/` folder containing raw results, integrity checks and SPSS export files. A successful pilot produces 50 matched rows. Keep the full 600-run design for more precise estimates, especially rare recovery events. Neither design includes PreGAN+.

### Open the updated pilot graphs

After validation the launcher prints the path to `local_runs/pilot_200/comparison/six_graphs.spv`. The 600-run reference remains unchanged. The optional React dashboard can be unavailable without blocking the experiment.

- The pilot folder contains the four-scheduler wide CSV and analysis syntax (50 matched blocks).
- Its `comparison` subfolder contains the six static charts, `measured.csv`, `measured.sav` and `measured.sps`. The comparison dataset contains 50 Proposed runs and one PreGAN+ literature summary with separate fields. Do not count it as a run. Set the SPSS working directory to this subfolder before running the syntax for editable charts.
- The launcher installs missing graph packages in the active virtual environment. With system Python, install them using `python -m pip install pandas matplotlib pyreadstat`.

To rebuild a completed pilot without starting Docker or repeating the benchmark, use PowerShell from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts\windows_launcher.py --export-only "local_runs\pilot_200"
```

## Quick Start (After Cloning)

### 1. Create Python Virtual Environment

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux/macOS**:
  ```bash
  source .venv/bin/activate
  ```

Install Python dependencies:

```bash
pip install -r edge-ai-orchestrator/requirements.txt
```

### 2. Prepare Dataset & Model Checkpoints (Fresh Clone Only)

`datasets/oxford-iiit-pet/` and `.pth` checkpoint binaries are excluded in `.gitignore`. If `edge-ai-orchestrator/experiments/results/dataset_evaluation/checkpoints/` does not contain `mobilenet_v3_small_oxford_iiit_pet_37.pth` and `resnet18_oxford_iiit_pet_37.pth`, download Oxford-IIIT Pet and generate both checkpoints + `test_manifest.csv`:

```bash
python edge-ai-orchestrator/experiments/oxford_pet_evaluation.py
```

*(Pass `--device cpu` if running on a machine without CUDA.)*

### 3. Build and Start Docker Edge/Cloud Nodes & Orchestrator

```bash
cd edge-ai-orchestrator
docker compose up -d --build
```

Verify all services are running and registered (expect 4 registered agents: `edge-node-1`, `edge-node-2`, `edge-node-3`, `cloud-worker-1`):

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/state
```

- **Orchestrator API**: `http://localhost:8000`
- **Streamlit Dashboard**: `http://localhost:8501`

> **CPU-only hosts**: In `edge-ai-orchestrator/docker-compose.yml`, `edge-node-3` sets `gpus: all`. If Docker fails on a host without an NVIDIA GPU / Container Toolkit, remove the `gpus: all` line from `edge-node-3` before running `docker compose up -d --build`.

### 4. Start the React Dashboard (Optional)

From the repository root:

```bash
npm install --legacy-peer-deps
npm run dev
```

Set `PYTHON_ORCHESTRATOR_URL` if the FastAPI backend is not on `http://127.0.0.1:8000`.

---

## Running Experiments & Generating SPSS Datasets

The experiment framework (`edge-ai-orchestrator/experiments/experiment_framework.py`) runs matched `(scenario × seed)` blocks across all 4 schedulers (`ROUND_ROBIN`, `LEAST_LOADED`, `FIXED_THRESHOLD`, `PROPOSED_RISK_AWARE`) and 5 scenarios:

- **S1**: Normal operation
- **S2**: Real CPU overload on `edge-node-1-low` (`cgroup CPU >= 82%`)
- **S3**: Real RAM pressure on `edge-node-1-low` (`cgroup RAM >= 85%`)
- **S4**: Network degradation (`tc netem delay 350ms ± 50ms loss 3%` on `edge-node-1-low`)
- **S5**: Sudden node failure (mid-run `docker stop -t 1` on the busiest active edge node)

> **Important**: The committed reference dataset lives in `edge-ai-orchestrator/experiments/results/final_600/` and `analysis/SPSS/final_200/`. Pass a custom `--output-dir` when running your own experiments so historical reference data is not overwritten.

### Step A — Run 40-Run Validation First (`5 scenarios × 2 seeds × 4 algorithms`)

```bash
python edge-ai-orchestrator/experiments/experiment_framework.py ^
  --mode validation40 ^
  --tasks 12 ^
  --output-dir edge-ai-orchestrator/experiments/results/my_validation_40 ^
  --no-resume
```

*(On Linux/macOS bash, replace `^` with `\`.)*

Confirm `integrity_validation.json` reports `"status": "PASS"`.

### Step B — Run 200 experiments (`5 scenarios × 10 seeds × 4 algorithms`)

```bash
python edge-ai-orchestrator/experiments/experiment_framework.py ^
  --mode pilot200 ^
  --tasks 12 ^
  --output-dir edge-ai-orchestrator/experiments/results/my_final_200
```

- **Incremental Checkpoints & Resume**: Progress flushes after every run to `<output-dir>/checkpoints/completed_runs.jsonl`. If interrupted, re-run the exact same command *without* `--no-resume` to continue from the last completed run with zero duplicates.
- **Custom Subsets**: Pass `--seeds 0 1 2` or adjust `--tasks 12` for faster smoke/ablation runs.
- **Validate Existing Output**:
  ```bash
  python edge-ai-orchestrator/experiments/experiment_framework.py --validate-only --mode pilot200 --tasks 12 --output-dir edge-ai-orchestrator/experiments/results/my_final_200
  ```

### Step C — Convert Long-Format CSV to IBM SPSS Wide Format & Syntax

```bash
python analysis/SPSS/final_200/convert_to_wide.py ^
  --long edge-ai-orchestrator/experiments/results/my_final_200/run_metrics_long.csv ^
  --wide analysis/my_final_200/edge_ai_spss_wide.csv ^
  --dict analysis/my_final_200/variable_dictionary.csv ^
  --sps analysis/my_final_200/edge_ai_analysis.sps
```

This generates:
1. `edge_ai_spss_wide.csv` — 1 row per matched `(scenario, seed)` block (`50` rows × `55` columns for 10 seeds; missing values preserved as empty cells / `SYSMIS`, never zero-filled)
2. `variable_dictionary.csv` — SPSS formats, roles, and missingness rules
3. `edge_ai_analysis.sps` — Descriptives, Shapiro-Wilk/Kolmogorov-Smirnov normality tests, Repeated-Measures ANOVA (`GLM /WSFACTOR` with Mauchly's sphericity, Greenhouse-Geisser correction, Bonferroni pairwise comparisons, `95% CI` profile/errorbar charts, boxplots), and Friedman non-parametric tests

### Step D — Execute in IBM SPSS Statistics

**Via SPSS GUI**:
1. Open `edge_ai_analysis.sps` in IBM SPSS Statistics (26+).
2. Prepend `CD '<absolute-path-to-folder-containing-edge_ai_spss_wide.csv>'.` at the top (or set SPSS working directory to that folder), because `GET DATA` reads `'edge_ai_spss_wide.csv'` relatively.
3. Click **Run → All**.

**Via Bundled IBM SPSS Python3 Engine (Example for Windows SPSS 26)**:

```python
import spss
out_dir = r"D:\Project\Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator\analysis\my_final_200"
spss.StartSPSS()
spss.Submit(f"CD '{out_dir}'.")
spss.Submit(f"OMS /DESTINATION FORMAT=SPV OUTFILE='{out_dir}\\edge_ai_analysis_output.spv'.")
spss.Submit(f"OMS /DESTINATION FORMAT=TEXT OUTFILE='{out_dir}\\edge_ai_analysis_output.txt'.")
spss.Submit(f"INSERT FILE='{out_dir}\\edge_ai_analysis.sps' SYNTAX=BATCH.")
spss.Submit("OMSEND.")
spss.StopSPSS()
```

---

## Performance Notes (Why 600 Runs Take Time Even on RTX 3050)

Profiling of the validated 600-run execution shows **GPU neural network compute is only a tiny fraction of total wall-clock time**:

- Across all `7,201` inferences in `final_600`, total PyTorch inference time across all nodes was **`6.12 minutes` (`367.4s`)**; the **`2,400` CUDA inferences on RTX 3050 (`edge-node-3-high`) took only `61.87s` total (`20.63 ms` MobileNetV3-Small, `27.85 ms` ResNet18)**.
- Why the GPU didn't accelerate the other nodes:
  1. **Intentional Edge Heterogeneity**: Only `edge-node-3-high` (`4` CPUs, `8g`, `gpus: all`) uses CUDA; `edge-node-1-low` (`1` CPU) and `edge-node-2-medium` (`2` CPUs) intentionally run CPU-only PyTorch to model constrained edge hardware (`S2`/`S3`/`S4` stress `edge-node-1-low`).
  2. **Orchestration, Container & Teardown Overhead (~95% of wall-clock time)**:
     - Blocking `docker stats --no-stream` snapshots (each ~1.5–2.2s on Docker Desktop), repeated `docker exec` / `docker inspect` CLI subprocesses per run, baseline settle waits after `POST /admin/reset`, `tc netem` RTT settling (`S4`), `3.0s` heartbeat-timeout detection + `docker stop`/`start` recovery in `S5`, and API polling intervals.
- **Built-in Speed Optimizations in `experiment_framework.py`**:
  - Snapshot captures now use fast live `/state` `container_cgroup` telemetry by default instead of calling blocking `docker stats --no-stream` twice per run (`1,200` calls eliminated; pass `--docker-stats` if per-run `docker stats` engine verification snapshots are explicitly needed).
  - OS fault cleanup (`_cleanup_os_faults`) combines `/proc` process cleanup and `tc qdisc del` into a single `docker exec` call and runs only when OS faults were active or on initial setup.
  - Container liveness checks (`docker inspect`) run on startup, after `S5` container stops, or if `/state` shows missing agents.
  - Tighter submission (`0.01s`) and completion/reset polling intervals (`0.05s` / `0.10s`).

---

## Running Unit Tests

```bash
python -m pytest edge-ai-orchestrator/tests -q
```

See [docs/FINAL_600_RUN_EXPERIMENT_REPORT.md](docs/FINAL_600_RUN_EXPERIMENT_REPORT.md) for full experimental methodology, hardware/software hashes, statistical findings, and documented limitations.
