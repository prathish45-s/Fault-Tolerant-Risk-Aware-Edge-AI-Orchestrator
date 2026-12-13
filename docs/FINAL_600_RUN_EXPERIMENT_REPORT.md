# Final 600-Run Experiment & IBM SPSS Validation Report

**Project**: Fault-Tolerant Risk-Aware Multi-Action Orchestrator for Continuous AI Inference in Resource-Constrained Edge Environments  
**Report Timestamp (UTC)**: `2026-12-13T10:16:22Z`  
**Validation Status**: `PASS` (40-run validation passed; 600-run full matrix passed; 108/108 IBM SPSS Statistics 26 commands executed with 0 failures; 15/15 unit tests passed)

---

## 1. Execution Summary

Both experimental gates completed end-to-end using live Docker edge/cloud containers, real PyTorch neural network inference on Oxford-IIIT Pet test images (`mobilenet_v3_small` and `resnet18`), container cgroup telemetry, and genuine OS/container fault injection (`S1`–`S5`):

1. **Phase 1 Root-Cause Remediation**: Resolved orchestrator and agent blockers prior to data collection:
   - Decoupled asynchronous inference execution from the non-blocking agent heartbeat loop (`node_agent.py`) with model pre-warming and `reset_token` honor.
   - Enforced deterministic sorted node ordering (`baselines.py`), baseline state reset via `POST /admin/reset`, and stripped heavy base64 payloads from SQLite/state snapshots (`database.py`, `app.py`).
   - Enforced per-task configured `algorithm` isolation during reactive and proactive recovery (`coordinator.py`), accurate monotonic recovery timestamps (`detection_time <= decision_time <= restoration_time`), and `MIGRATING -> SCHEDULED` state restoration across all recovery actions (`KEEP`, `MIGRATE`, `SWITCH_MODEL`, `REPLICATE`, `CLOUD_FALLBACK`).
   - Rebuilt `experiment_framework.py` with matched `scenario × seed` workload blocks, randomized per-block algorithm ordering, verified baseline restoration before every run, pure-Python `/proc` stress-process cleanup, continuous `0.25s` cgroup telemetry sampling, incremental JSONL checkpointing, and NULL preservation for inapplicable/unmeasured metrics.
2. **Phase 2 Validation (`validation_40`)**: Executed `5 scenarios × 2 seeds × 4 algorithms = 40 runs` (`10` matched blocks, `480` logical tasks, `480` actual PyTorch inferences, `15/15` recovery events across `8/8` S5 runs). Integrity validation returned `"status": "PASS"`, and IBM SPSS Statistics 26 validated all syntax commands cleanly with zero errors prior to starting the 600-run matrix.
3. **Phase 3 Full Experiment (`final_600`)**: Executed `5 scenarios × 30 seeds (0..29) × 4 algorithms = 600 runs` (`150` matched blocks, `12` tasks per run = `7,200` logical tasks, `7,217` execution attempt rows, `7,201` actual PyTorch inferences).
   - **Mid-Run Engineering Interventions (Checkpoint-Preserved)**:
     - After run `15/600` (`S4-seed-00`), an interrupted attempt lacking a completed inference payload raised `KeyError: 'ground_truth_label'` on `submitted_meta` lookup in `experiment_framework.py`; added `ground_truth_label` to both `submitted_meta` dictionaries and resumed cleanly from the `15` saved checkpoints.
     - After run `306/600` (`S2-seed-15 FIXED_THRESHOLD`), a `180s` task timeout exposed that `_apply_decision()` in `coordinator.py` left `task.status == TaskStatus.MIGRATING` when `KEEP` was selected after execution timeout, alongside SQLite synchronous disk spikes during high-rate telemetry persistence (`database.py`, `app.py`, `heartbeat.py`, `node_agent.py`). Fixed all four root causes, verified `15/15` unit tests passing, restarted runtime containers, and resumed cleanly from `306/600` through `600/600` without altering scheduling logic, workloads, or fault parameters.

---

## 2. Actual Run Counts & Coverage

Verified by `edge-ai-orchestrator/experiments/results/final_600/integrity_validation.json` and direct CSV reconciliation (`2026-12-13T10:16:22Z`):

| Dimension | Expected | Verified Observed | Status |
|---|---:|---:|---|
| Total Run Records (`run_metrics_long.csv`) | `600` | `600` (`600` unique `run_id`) | Exact Match |
| Matched `scenario × seed` Blocks | `150` | `150` (`edge_ai_spss_wide.csv` = `150` rows, `55` columns) | Exact Match |
| Algorithms per Block | `4` | `4` (`ROUND_ROBIN`, `LEAST_LOADED`, `FIXED_THRESHOLD`, `PROPOSED_RISK_AWARE`) | `150` blocks complete (`150/150`) |
| Scenarios Covered | `5` (`S1`–`S5`) | `S1` (`30` blocks / `120` runs), `S2` (`30`/`120`), `S3` (`30`/`120`), `S4` (`30`/`120`), `S5` (`30`/`120`) | Exact Match |
| Seeds Covered | `30` (`0..29`) | `0..29` (`30` unique seeds) | Exact Match |
| Logical Tasks | `7,200` | `7,200` (`7,200` `COMPLETED`, `0` permanently `FAILED`) | Verified |
| Execution Attempt Rows (`task_events.csv`) | >= `7,200` | `7,217` unique `execution_attempt_id` (`7,201` `COMPLETED`, `14` `NOT_STARTED`, `2` `INTERRUPTED`) | Verified |
| Actual PyTorch Neural Network Inferences | >= `7,200` | `7,201` (`inference_source == "actual_neural_network"`) | Verified |
| Recovery Events (`recovery_events.csv`) | Measured | `249` unique `recovery_event_id` (`237` `success=True`, `12` `success=False`) | Verified |

---

## 3. Experimental Design, Hardware & Software Configuration

From `edge-ai-orchestrator/experiments/results/final_600/experiment_metadata.json`:

- **Host OS & Python**: `Windows-11-10.0.26300-SP0`, Python `3.12.10` (`MSC v.1943 64 bit (AMD64)`)
- **Host CPU & RAM**: `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` physical cores / `16` logical cores), `15.63 GB` host RAM
- **Container Runtime**: Docker Server `29.10.1`
  - `edge-node-1-low` (`1.0` CPU, `2g` RAM limit, `NET_ADMIN` for `tc netem`) — Image `sha256:1741c6dad6a25ab789cd3aecdbf88cb7f7b4123e4e51589155f1b85477c60397`
  - `edge-node-2-medium` (`2.0` CPUs, `4g` RAM) — Image `sha256:e07038dc21f273f6773333bdca551bb814c74bb1aa4fc8d88c078d381f287f23`
  - `edge-node-3-high` (`4.0` CPUs, `8g` RAM, NVIDIA GPU CUDA) — Image `sha256:16090a4e14c82a9714ba1b97f0a9a6882021f441db34a9db5ef7b07c0135341e`
  - `cloud-worker-1` (`4.0` CPUs, `8g` RAM) — Image `sha256:9d047c286de77a7f90d7778168cb20910de1619bc1ba82acd04622e51d287965`
  - `edge-ai-orchestrator` (`FastAPI` / `Uvicorn`, SQLite persistence) — Image `sha256:24c3e172e4a96e3a2f704911e67cfbe7d674b58a537846665828f4084386b619`
- **Statistical Software**: IBM SPSS Statistics `26.0.0.0` (bundled Python3 OMS execution)
- **Key Python Packages**: `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `fastapi==0.168.0`, `uvicorn==0.56.0`, `numpy==2.5.4`, `pandas==3.1.2`, `psutil==7.2.2`, `requests==2.34.2`, `scikit-learn==1.10.0`
- **Model Checkpoints (SHA-256)**:
  - `mobilenet_v3_small_oxford_iiit_pet_37.pth`: `f81218afb56699e28d3bbe08237e33f317ec767088500d71c55657f69c6eb8de`
  - `resnet18_oxford_iiit_pet_37.pth`: `5001d7ca77351d747ae5742b3040bfcf279dab0516d28dfd2e783833e5e40093`
- **Tracked Configuration / Code SHA-256 Hashes**:
  - `experiment_framework.py`: `d1ef420b3fc52b8bc38e1a6bba6584a588bc8ee7c9c18f009c43c4e9e4a7f38d`
  - `app.py`: `98b1afa55805235629d690c0c4957a4a67d1b25c0ae944144953eaedd20d85c8`
  - `node_agent.py`: `08c60fc815913ae3c664fad91a232314669b041d3ae64dc24ddde18a74282109`
  - `docker-compose.yml`: `bcba251b66b4f75ef5c2528d090a1cc6dc8d40cd97ac068d0a58984bbc0165dc`
  - `models_registry.json`: `fd7dc81989335026960e2b0a83d94424d5ef289f77f1108dbb0cd7e94c557488`
  - `decision_weights.json`: `6d827127b40f44387ce8bd0da734d0f1ef73e50f9675f7f538c8cd537866c0c1`
  - `test_manifest.csv`: `cc93e7735339cdae7f99b7ad8c1b79c838eaff98928c6e467c89d2541d365358`

### Fault Scenarios (`S1`–`S5`)

- **S1 — Normal operation**: Baseline steady-state execution with pre-warmed models; no fault injected.
- **S2 — CPU overload**: Real Python CPU burn process spawned inside 1-CPU `edge-node-1-low`, verified at container cgroup CPU >= `82%` before task submission.
- **S3 — RAM pressure**: Real memory allocation inside `edge-node-1-low` targeting `88.5%` of the `2 GiB` cgroup limit, verified >= `85%` before task submission.
- **S4 — Network degradation**: Linux `tc qdisc replace dev eth0 root netem delay 350ms 50ms distribution normal loss 3%` inside `edge-node-1-low`, verified at RTT >= `250 ms` before task submission.
- **S5 — Sudden node failure**: Real `docker stop -t 1` mid-run on the active edge container carrying batch-1 tasks (`4` initial tasks submitted, node stopped, then remaining `8` tasks submitted).

---

## 4. Overall & Per-Scenario Performance Results (`N = 600` Runs)

### Overall Aggregated Outcomes (`N = 150` Matched Blocks per Algorithm)

| Algorithm | Mean Latency (ms) | Mean P95 Latency (ms) | Throughput (tasks/s) | SLA Violation Rate (%) | Completion Rate (%) | Mean Accuracy (%) | Mean Timed Recovery (ms) (`n` blocks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ROUND_ROBIN` | `708.84 ± 630.43` | `1989.69` | `2.641` | `22.17%` | `100.00%` | `86.00%` | `4439.7` (`n=27`) |
| `LEAST_LOADED` | `444.33 ± 232.72` | `1143.48` | `2.775` | `17.89%` | `100.00%` | `86.00%` | `4403.5` (`n=26`) |
| `FIXED_THRESHOLD` | `777.48 ± 553.63` | `2251.66` | `2.600` | `26.17%` | `100.00%` | `86.00%` | `4600.1` (`n=30`) |
| `PROPOSED_RISK_AWARE` | `424.56 ± 214.35` | `940.00` | `2.865` | `18.56%` | `100.00%` | `87.89%` | `4643.6` (`n=26`) |

*Note*: Across `7,217` dispatch attempts, `PROPOSED_RISK_AWARE` dynamically preferred `resnet18` (`1,778` attempts vs `22` `mobilenet_v3_small`), driving its higher classification accuracy (`87.89%` vs `86.00%`) while still achieving the lowest overall mean latency (`424.56 ms`), lowest tail P95 latency (`940.00 ms`), and highest throughput (`2.865 tasks/s`).

### Scenario × Algorithm Breakdown (`N = 30` Matched Blocks per Scenario)

| Scenario | Algorithm | Mean Latency (ms) | Median Latency (ms) | P95 Latency (ms) | Throughput (tasks/s) | SLA Viol (%) | CPU Util (%) | Mem (MiB) | Acc (%) | Timed Rec (ms) (`n`) | Migrations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1` | `ROUND_ROBIN` | `345.43` | `290.57` | `660.75` | `4.043` | `13.33%` | `8.04%` | `642.6` | `85.00%` | `NULL` (`0`) | `0` |
| `S1` | `LEAST_LOADED` | `331.75` | `292.40` | `595.06` | `4.135` | `11.39%` | `6.81%` | `642.5` | `85.00%` | `NULL` (`0`) | `0` |
| `S1` | `FIXED_THRESHOLD` | `388.75` | `357.68` | `632.39` | `4.194` | `16.39%` | `8.19%` | `642.6` | `85.00%` | `NULL` (`0`) | `0` |
| `S1` | `PROPOSED_RISK_AWARE` | `357.96` | `320.58` | `612.17` | `4.075` | `15.00%` | `7.99%` | `642.2` | `86.67%` | `NULL` (`0`) | `0` |
| `S2` | `ROUND_ROBIN` | `412.46` | `367.57` | `765.47` | `2.862` | `19.72%` | `37.74%` | `644.8` | `87.78%` | `NULL` (`0`) | `0` |
| `S2` | `LEAST_LOADED` | `418.75` | `352.85` | `827.07` | `2.812` | `20.00%` | `37.99%` | `644.4` | `87.78%` | `NULL` (`0`) | `0` |
| `S2` | `FIXED_THRESHOLD` | `469.99` | `393.37` | `903.04` | `2.734` | `24.72%` | `41.25%` | `644.3` | `87.78%` | `NULL` (`0`) | `0` |
| `S2` | `PROPOSED_RISK_AWARE` | `431.66` | `380.32` | `787.80` | `2.829` | `21.67%` | `39.23%` | `644.7` | `91.11%` | `NULL` (`0`) | `0` |
| `S3` | `ROUND_ROBIN` | `289.49` | `270.87` | `477.17` | `2.875` | `11.11%` | `10.20%` | `1095.2` | `83.61%` | `NULL` (`0`) | `0` |
| `S3` | `LEAST_LOADED` | `289.44` | `273.68` | `492.02` | `2.727` | `9.72%` | `8.85%` | `1095.1` | `83.61%` | `NULL` (`0`) | `0` |
| `S3` | `FIXED_THRESHOLD` | `363.23` | `351.84` | `556.63` | `2.549` | `17.22%` | `11.83%` | `1095.6` | `83.61%` | `NULL` (`0`) | `0` |
| `S3` | `PROPOSED_RISK_AWARE` | `346.23` | `317.84` | `594.31` | `2.559` | `14.44%` | `9.35%` | `1095.2` | `84.44%` | `NULL` (`0`) | `0` |
| `S4` | `ROUND_ROBIN` | `1895.54` | `409.07` | `5862.47` | `1.254` | `44.17%` | `4.59%` | `645.0` | `89.72%` | `NULL` (`0`) | `10` |
| `S4` | `LEAST_LOADED` | `729.01` | `362.02` | `2446.46` | `1.942` | `31.94%` | `7.09%` | `644.5` | `89.72%` | `NULL` (`0`) | `3` |
| `S4` | `FIXED_THRESHOLD` | `1720.55` | `416.51` | `6263.15` | `1.359` | `37.78%` | `5.78%` | `645.0` | `89.72%` | `NULL` (`0`) | `11` |
| `S4` | `PROPOSED_RISK_AWARE` | `395.06` | `340.32` | `784.98` | `2.714` | `19.44%` | `9.53%` | `644.4` | `90.56%` | `NULL` (`0`) | `1` |
| `S5` | `ROUND_ROBIN` | `601.26` | `281.53` | `2182.59` | `2.169` | `22.50%` | `3.45%` | `646.9` | `83.89%` | `4439.7` (`27`) | `58` |
| `S5` | `LEAST_LOADED` | `452.72` | `261.71` | `1356.79` | `2.260` | `16.39%` | `4.31%` | `640.3` | `83.89%` | `4403.5` (`26`) | `28` |
| `S5` | `FIXED_THRESHOLD` | `944.90` | `378.36` | `2903.11` | `2.162` | `34.72%` | `4.94%` | `647.7` | `83.89%` | `4600.1` (`30`) | `89` |
| `S5` | `PROPOSED_RISK_AWARE` | `591.91` | `303.14` | `1920.74` | `2.146` | `22.22%` | `4.83%` | `626.9` | `86.67%` | `4643.6` (`26`) | `46` |

---

## 5. Retried Attempts, Failed Recovery Attempts & Missingness Rules

- **Task Retries & Execution Attempts**: All `7,200` logical tasks reached `COMPLETED` after recovery where needed (`0` permanently `FAILED` logical tasks), across `7,217` execution attempt records:
  - `COMPLETED`: `7,201` (includes `1` duplicate completion where a replica/original attempt finished concurrently)
  - `NOT_STARTED`: `14` (`FIXED_THRESHOLD`: `8`, `ROUND_ROBIN`: `4`, `LEAST_LOADED`: `2`)
  - `INTERRUPTED`: `2` (`FIXED_THRESHOLD`: `1`, `ROUND_ROBIN`: `1`)
- **Recovery Events (`249` total across `recovery_events.csv`)**:
  - **Successful Recoveries (`237`)**: `S5` (`211`: `FIXED_THRESHOLD` `88`, `ROUND_ROBIN` `51`, `PROPOSED_RISK_AWARE` `46`, `LEAST_LOADED` `26`), `S4` (`25`: `FIXED_THRESHOLD` `11`, `ROUND_ROBIN` `10`, `LEAST_LOADED` `3`, `PROPOSED_RISK_AWARE` `1`), `S2` (`1`: `PROPOSED_RISK_AWARE`).
  - **Unsuccessful Recovery Records Retained (`12`, `success == False`)**: `10` in `S5` (`ROUND_ROBIN` `6`: `dec-812ebdcf`, `dec-b254e268`, `dec-85e6bca4`, `dec-b12d217a`, `dec-f62f7ff0`, `dec-3e1b8950`; `LEAST_LOADED` `2`: `dec-1cc28cdb`, `dec-e86d7114`; `FIXED_THRESHOLD` `1`: `dec-f1aa5404`; `PROPOSED_RISK_AWARE` `1`: `dec-00c97856`), `1` in `S4` (`FIXED_THRESHOLD`: `dec-7ea98ac2`), and `1` in `S1` (`PROPOSED_RISK_AWARE`: `dec-323daca1`), totaling `12` unsuccessful/superseded recovery records retained with NULL `restoration_time` and NULL `recovery_time_ms`.
- **S5 Runs with Zero Recovery Attempts (`7/120`)**: `4` in `PROPOSED_RISK_AWARE` (`seeds 03, 21, 22, 24`), `2` in `LEAST_LOADED` (`seeds 19, 23`), and `1` in `ROUND_ROBIN` (`seed 23`), because batch-1 tasks had already finished on the target node before `docker stop -t 1` completed (`113/120` S5 runs triggered real container-failure recovery).
- **NULL / SYSMIS Preservation Counts (`run_metrics_long.csv`)**:
  - `recovery_time_ms` NULL rows: `491/600` (`109` S5 runs had timed fault-to-restoration measurements; S1–S4 lack injected `fault_time` so `recovery_time_ms` remains NULL).
  - `recovery_success_rate_pct` NULL rows: `475/600` (`125` runs had >=1 recovery attempt: `113` S5 + `10` S4 + `1` S2 + `1` S1).
  - `replication_overhead_ms` NULL rows: `600/600` (`0` `REPLICATE` actions occurred at runtime).
  - `energy_joules` NULL rows: `600/600` (`"energy_measurement_method": "not_measured"` — no hardware joule meter available inside Windows/Docker containers).

---

## 6. Data Integrity Validation Results

`edge-ai-orchestrator/experiments/results/final_600/integrity_validation.json` (`"status": "PASS"`, re-verified at `2026-12-13T10:16:22Z`) passed all 10 automated checks:
`run_count_exact`, `unique_run_ids`, `complete_matched_blocks`, `unique_execution_attempt_ids`, `unique_recovery_event_ids`, `timestamp_monotonicity`, `actual_neural_network_inference_verified`, `failed_tasks_and_attempts_retained`, `missing_values_preserved_as_null`, and `metric_reconciliation_exact`.

---

## 7. IBM SPSS Statistics 26 Execution Status & Results

- **Execution Status**: **EXECUTED IN FULL** via IBM SPSS Statistics `26.0.0.0` (`108` syntax commands executed, `0` failures) on `analysis/SPSS/final_600/edge_ai_analysis.sps` reading `analysis/SPSS/final_600/edge_ai_spss_wide.csv` (`N = 150` matched blocks). Outputs saved in `.spv`, `.html`, and `.txt`.
- **Normality Assessment (`Shapiro-Wilk`, `df = 150`)**:
  - `mean_latency_ms` (`W = 0.731..0.892`, all `p < .001`), `p95_latency_ms` (`W = 0.766..0.846`, all `p < .001`), `throughput_tasks_per_sec` (`W = 0.894..0.950`, all `p < .001`), and `sla_violation_rate_pct` (`W = 0.852..0.932`, all `p < .001`) reject strict normality due to multi-scenario skewness; hence both Greenhouse-Geisser corrected repeated-measures ANOVA and non-parametric Friedman tests are reported.
  - `recovery_time_ms` (`N = 21` complete S5 blocks): `ROUND_ROBIN` (`W = 0.952, p = .371`) and `LEAST_LOADED` (`W = 0.981, p = .937`) did not reject normality, whereas `FIXED_THRESHOLD` (`W = 0.732, p < .001`) and `PROPOSED_RISK_AWARE` (`W = 0.597, p < .001`) did.
- **Repeated-Measures ANOVA (Overall `N = 150`, Within-Subject Factor `algorithm`)**:
  - **`mean_latency_ms`**: Mauchly's `W = 0.185, chi^2(5) = 249.088, p < .001` (`epsilon = 0.493`); Greenhouse-Geisser `F(1.479, 220.353) = 43.458, p < .001, partial eta^2 = .226, observed power = 1.000`. Bonferroni pairwise: `PROPOSED_RISK_AWARE` is significantly faster than `ROUND_ROBIN` (`-284.27 ms, p < .001`) and `FIXED_THRESHOLD` (`-352.92 ms, p < .001`), and statistically indistinguishable from `LEAST_LOADED` overall (`-19.77 ms, p = 1.000`). `algorithm × scenario` interaction: Greenhouse-Geisser `F(11.753, 426.040) = 114.500, p < .001, partial eta^2 = .760, observed power = 1.000`.
  - **`median_latency_ms`**: Mauchly's `W = 0.832, p < .001` (`epsilon = 0.885`); Greenhouse-Geisser `F(2.656, 395.695) = 9.186, p < .001, partial eta^2 = .058`.
  - **`p95_latency_ms`**: Mauchly's `W = 0.151, chi^2(5) = 278.906, p < .001` (`epsilon = 0.471`); Greenhouse-Geisser `F(1.412, 210.360) = 43.205, p < .001, partial eta^2 = .225`. Bonferroni pairwise: `PROPOSED_RISK_AWARE` outperforms `ROUND_ROBIN` (`-1049.69 ms, p < .001`) and `FIXED_THRESHOLD` (`-1311.66 ms, p < .001`); vs `LEAST_LOADED` (`-203.48 ms, p = .115`). `algorithm × scenario`: `F = 128.632, p < .001, partial eta^2 = .780`.
  - **`throughput_tasks_per_sec`**: Mauchly's `W = 0.662, p < .001` (`epsilon = 0.785`); Greenhouse-Geisser `F(2.354, 350.817) = 4.556, p = .008, partial eta^2 = .030`. Bonferroni pairwise: `PROPOSED_RISK_AWARE` exceeds `FIXED_THRESHOLD` (`+0.265 tasks/s, p = .014`). `algorithm × scenario`: `F = 7.290, p < .001, partial eta^2 = .167`.
  - **`sla_violation_rate_pct`**: Mauchly's `W = 0.946, p = .145` (`epsilon = 0.964`); Sphericity Assumed `F(3, 447) = 12.160, p < .001` (Greenhouse-Geisser `F(2.891, 430.687) = 12.160, p < .001, partial eta^2 = .075`). Bonferroni pairwise: `PROPOSED_RISK_AWARE` significantly reduces violations vs `FIXED_THRESHOLD` (`-7.611 pp, p < .001`). `algorithm × scenario`: `F = 5.587, p < .001, partial eta^2 = .134`.
  - **`cpu_utilization_pct`**: Mauchly's `W = 0.869, p = .001`; Greenhouse-Geisser `F(2.729, 406.552) = 11.568, p < .001, partial eta^2 = .072`.
  - **`memory_usage_mb`**: Mauchly's `W = 0.009, p < .001` (`epsilon = 0.363`); Greenhouse-Geisser `F(1.090, 162.449) = 2.714, p = .098, partial eta^2 = .018` (not significant after sphericity correction).
  - **`mean_accuracy_pct`**: Greenhouse-Geisser `F(1.000, 149.000) = 9.390, p = .003, partial eta^2 = .059`; Bonferroni pairwise: `PROPOSED_RISK_AWARE` exceeds each baseline by `+1.889 pp` (`p = .016`).
  - **`completion_rate_pct`**: Constant `100.0%` across all `600` runs (`SS = 0.0`, ANOVA/Friedman omitted as degenerate).
  - **`recovery_time_ms` (`N = 21` complete S5 blocks)**: Mauchly's `W = 0.316, p = .001` (`epsilon = 0.735`); Greenhouse-Geisser `F(2.206, 44.119) = 2.975, p = .057, partial eta^2 = .129` (non-significant; all pairwise Bonferroni `p >= .216`).
  - **`recovery_success_rate_pct` (`N = 24` complete blocks)**: Mauchly's `W = 0.241, p < .001` (`epsilon = 0.709`); Greenhouse-Geisser `F(2.126, 48.906) = 1.762, p = .181, partial eta^2 = .071` (non-significant).
- **Non-Parametric Friedman Tests (`df = 3`)**:
  - Overall (`N = 150`): `mean_latency_ms` (`chi^2 = 92.616, p < .001`), `median_latency_ms` (`chi^2 = 50.744, p < .001`), `p95_latency_ms` (`chi^2 = 76.056, p < .001`), `throughput_tasks_per_sec` (`chi^2 = 5.544, p = .136`), `sla_violation_rate_pct` (`chi^2 = 43.246, p < .001`), `cpu_utilization_pct` (`chi^2 = 47.704, p < .001`), `memory_usage_mb` (`chi^2 = 13.352, p = .004`), `mean_accuracy_pct` (`chi^2 = 22.154, p < .001`).
  - Complete-block recovery subsets: `recovery_time_ms` (`N = 21, chi^2 = 6.314, p = .097`), `recovery_success_rate_pct` (`N = 24, chi^2 = 3.273, p = .351`).
  - Stratified by Scenario (`N = 30` each):
    - `S1` `mean_latency_ms`: `chi^2 = 10.840, p = .013`; `median_latency_ms`: `chi^2 = 21.280, p < .001`; `p95_latency_ms`: `chi^2 = 2.680, p = .444`; `sla_violation_rate_pct`: `chi^2 = 5.776, p = .123`.
    - `S2` `mean_latency_ms`: `chi^2 = 6.280, p = .099`; `median_latency_ms`: `chi^2 = 11.080, p = .011`; `mean_accuracy_pct`: `chi^2 = 14.294, p = .003`; `cpu_utilization_pct`: `chi^2 = 41.640, p < .001`.
    - `S3` `mean_latency_ms`: `chi^2 = 15.080, p = .002`; `median_latency_ms`: `chi^2 = 14.680, p = .002`; `sla_violation_rate_pct`: `chi^2 = 6.763, p = .080`.
    - `S4` `mean_latency_ms`: `chi^2 = 77.000, p < .001`; `p95_latency_ms`: `chi^2 = 75.880, p < .001`; `throughput`: `chi^2 = 49.000, p < .001`; `sla_violation_rate_pct`: `chi^2 = 43.098, p < .001`.
    - `S5` `mean_latency_ms`: `chi^2 = 59.680, p < .001`; `p95_latency_ms`: `chi^2 = 63.520, p < .001`; `sla_violation_rate_pct`: `chi^2 = 27.862, p < .001`; `mean_accuracy_pct`: `chi^2 = 16.200, p = .001`.

---

## 8. Output File Locations

Note on repository structure: all experiment datasets in this repository reside under `edge-ai-orchestrator/experiments/results/` (there is no top-level `experiments/` folder outside `edge-ai-orchestrator/`), while SPSS exports live under repo-root `analysis/SPSS/`.

### Full 600-Run Experiment Outputs (`edge-ai-orchestrator/experiments/results/final_600/`)
- [run_metrics_long.csv](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/run_metrics_long.csv) (`600` data rows, `45` columns, `310,149` bytes)
- [task_events.csv](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/task_events.csv) (`7,217` attempt rows across `7,200` logical tasks, `3,669,344` bytes)
- [recovery_events.csv](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/recovery_events.csv) (`249` recovery event rows, `63,962` bytes)
- [experiment_metadata.json](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/experiment_metadata.json) (`4,684` bytes)
- [integrity_validation.json](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/integrity_validation.json) (`1,227` bytes, `"status": "PASS"`)
- Checkpoints preserved in [completed_runs.jsonl](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/checkpoints/completed_runs.jsonl) and [run_snapshots.jsonl](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/final_600/checkpoints/run_snapshots.jsonl)

### IBM SPSS Export & Statistical Outputs (`analysis/SPSS/final_600/`)
- [edge_ai_spss_wide.csv](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/final_600/edge_ai_spss_wide.csv) (`150` matched scenario×seed rows, `55` columns, `95,054` bytes)
- [edge_ai_analysis.sps](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/final_600/edge_ai_analysis.sps) (`25,339` bytes)
- [variable_dictionary.csv](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/final_600/variable_dictionary.csv) (`55` variable definitions, `11,276` bytes)
- [edge_ai_analysis_output.spv](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/final_600/edge_ai_analysis_output.spv) (`1,356,532` bytes — native IBM SPSS Viewer workbook with tables and plots)
- [edge_ai_analysis_output.html](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/final_600/edge_ai_analysis_output.html) (`8,547,605` bytes)
- [edge_ai_analysis_output.txt](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/final_600/edge_ai_analysis_output.txt) (`650,338` bytes)

### Validation Gate Archive (`validation_40`)
- [validation_40 integrity_validation.json](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/edge-ai-orchestrator/experiments/results/validation_40/integrity_validation.json) and [validation_40 SPSS files](file:///D:/Project/Fault-Tolerant-Risk-Aware-Edge-AI-Orchestrator/analysis/SPSS/validation_40/edge_ai_spss_wide.csv)

---

## 9. Remaining Limitations

1. **Unmeasured Energy Telemetry (`NULL`)**: `energy_joules` is `NULL` across all `600` runs (`energy_measurement_method = "not_measured"`) because Windows Docker desktop containers do not expose hardware CPU/GPU RAPL energy counters per task.
2. **Proactive Multi-Action Branch Activation (`REPLICATE` / `CLOUD_FALLBACK` / `SWITCH_MODEL`)**: Under the evaluated workloads (`12` tasks/run across `S1`–`S5`), `MultiActionDecisionEngine` exercised `KEEP` (`6,971` attempts, frequently upgrading model choice to `resnet18` under `PROPOSED_RISK_AWARE`) and `MIGRATE` (`246` attempts), leaving `replication_count = 0`, `cloud_fallback_count = 0`, and `replication_overhead_ms = NULL` across all `600` runs.
3. **Complete-Block Recovery Sample Size (`N = 21` / `N = 24`) & Zero Permanent Task Loss**: All `7,200` logical tasks completed after recovery (`completion_rate_pct = 100.0%`, making `completion_rate_pct` ANOVA degenerate); `7` of `120` S5 runs completed batch-1 before `docker stop -t 1` took effect, leaving `21` complete matched blocks for `recovery_time_ms` ANOVA (non-significant, `p = .057` Greenhouse-Geisser / `p = .097` Friedman).
4. **S2/S3 Saturation & Risk Threshold Calibration**: On the host Docker setup, `S2` and `S3` stressed only `edge-node-1` (`1` of `3` edge nodes), so `ROUND_ROBIN` and `LEAST_LOADED` showed slightly lower mean latency in `S3` than `FIXED_THRESHOLD` and `PROPOSED_RISK_AWARE` (which frequently selected heavier `resnet18`), while `PROPOSED_RISK_AWARE`'s largest latency advantage occurred in `S4` network degradation (`395.06 ms` vs `1895.54 ms` `ROUND_ROBIN`).
5. **Trained ML Risk Predictor Unused**: Runtime risk evaluation used rule-based scoring (`risk_scorer.py`), as no offline supervised dataset was configured to train `evaluate_node_ml()`.
