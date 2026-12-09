# Fault-Tolerant Risk-Aware Multi-Action Orchestrator for Continuous AI Inference in Resource-Constrained Edge Environments

A research prototype for autonomous edge-AI orchestration. The system continuously monitors resource-constrained edge devices (Raspberry Pi, Jetson Nano, Jetson AGX Orin classes), forecasts resource degradation and failure risks, and executes autonomous recovery actions (**KEEP, MIGRATE, SWITCH_MODEL, REPLICATE, CLOUD_FALLBACK**) to maintain uninterrupted AI inference without task loss.

---

## 1. System Architecture

```text
                               +----------------------------------------+
                               |        Client / Dashboard (UI)         |
                               +----------------------------------------+
                                                   |  Task Submission & Telemetry Stream
                                                   v
                       +--------------------------------------------------------+
                       |              CENTRAL ORCHESTRATOR                      |
                       |                                                        |
                       |  +---------------------+    +-----------------------+  |
                       |  |    Task Manager     |    |    Model Registry     |  |
                       |  |  (Queue, Retries,   |    | (MobileNetV3, ResNet) |  |
                       |  |   Deduplication)    |    |  (Latency & Accuracy) |  |
                       |  +---------------------+    +-----------------------+  |
                       |             |                           |              |
                       |             v                           v              |
                       |  +--------------------------------------------------+  |
                       |  |         Multi-Action Decision Engine             |  |
                       |  |  Actions: KEEP | MIGRATE | SWITCH_MODEL |       |  |
                       |  |           REPLICATE | CLOUD_FALLBACK             |  |
                       |  +--------------------------------------------------+  |
                       |             ^                           ^              |
                       |             |                           |              |
                       |  +---------------------+    +-----------------------+  |
                       |  |     Risk Engine     |    | Recovery Coordinator  |  |
                       |  | (Rule & ML Predict) |    | (Heartbeat & Timeout) |  |
                       |  +---------------------+    +-----------------------+  |
                       +--------------------------------------------------------+
                                    |              |              |
                   Telemetry/Heartbeat   Inference Dispatch   Autonomous Re-routing
                                    v              v              v
       +-----------------------+ +--------------------+ +-----------------------+ +----------------------+
       |      Edge Node 1      | |    Edge Node 2     | |      Edge Node 3      | |    Cloud Fallback    |
       |  (Raspberry Pi 4)     | |   (Jetson Nano)    | |  (Jetson AGX Orin)    | |    Worker (L4 GPU)   |
       | Low CPU / 2GB RAM     | | Med CPU / 4GB RAM  | | High CPU / 16GB RAM   | | High Throughput      |
       | Battery Powered       | | Maxwell GPU        | | Ampere Tensor GPU     | | Remote SLA Backstop  |
       +-----------------------+ +--------------------+ +-----------------------+ +----------------------+
```

---

## 2. Mathematical Formulations

### A. Risk Scoring Function $R(n)$

For node $n$, composite degradation risk $R(n) \in [0.0, 1.0]$ is computed as:

$$R(n) = \max \left( \sum_{i=1}^{7} w_i \cdot s_i(n), \; \text{Escalation}(CPU, RAM, Temp) \right)$$

Where:
- $s_1$: CPU utilization and velocity trend $\left(\frac{CPU}{100} + \alpha \Delta CPU\right)$ ($w_1 = 0.25$)
- $s_2$: Memory saturation and trend $\left(\frac{RAM}{100} + \beta \Delta RAM\right)$ ($w_2 = 0.25$)
- $s_3$: Thermal throttling proxy $T_c$ ($w_3 = 0.15$)
- $s_4$: Battery discharge / remaining power proxy ($w_4 = 0.10$)
- $s_5$: Network latency & jitter $\frac{L_{net}}{L_{max}}$ ($w_5 = 0.10$)
- $s_6$: Task queue congestion $\frac{Q_{len}}{Q_{max}}$ ($w_6 = 0.10$)
- $s_7$: Historical consecutive failure count ($w_7 = 0.05$)

**Bottleneck Escalation:** If $CPU \ge 82\%$ or $RAM \ge 85\%$ or $Temp \ge 75^\circ\text{C}$, the node risk escalates non-linearly to prevent catastrophic dropping of active tasks.

### B. Weighted Node Selection Utility $U(n, \tau)$

For task $\tau$ with deadline $D_\tau$ and target accuracy $A_\tau$:

$$U(n, \tau) = w_r (1 - R(n)) + w_h \text{Headroom}(n) + w_l \text{Margin}(D_\tau, L_{n, \tau}) + w_e \text{Battery}(n) - P_{queue}$$

---

## 3. The Five Autonomous Actions

| Action | Trigger Condition | Execution Mechanism |
|---|---|---|
| **KEEP** | $R(n) \le 0.60$ and expected latency $\le D_\tau$ | Task executes on assigned node without migration overhead. |
| **MIGRATE** | $R(n) \ge 0.75$ or heartbeat loss | Safely reassigns queued/unfinished task to healthier node; updates state to `MIGRATING`. |
| **SWITCH_MODEL** | Current model latency exceeds $D_\tau$ on node | Automatically switches to lighter model (e.g. MobileNetV3-Small) meeting $A_\tau$. |
| **REPLICATE** | High-accuracy task ($A_\tau \ge 70\%$) on precarious node ($R(n) \ge 0.65$) | Dispatches duplicate to second device; thread-safe lock ensures first arrival wins. |
| **CLOUD_FALLBACK** | All edge nodes unavailable or critical | Routes task to cloud worker with SLA guarantee. |

---

## 4. Execution & Quickstart

### Prerequisites
- Python 3.10+
- Optional: Docker & Docker Compose

### Running Unit Tests
All 8 verification scenarios from Section 7 run via standard Python:
```bash
python3 -m unittest edge-ai-orchestrator/tests/test_orchestrator.py
```

### Running Comparative Benchmarks
Compare Round Robin, Least Loaded, Fixed Threshold, and Proposed Risk-Aware Multi-Action:
```bash
python3 edge-ai-orchestrator/experiments/benchmark_runner.py
```

### Running with Docker Compose
```bash
cd edge-ai-orchestrator
docker-compose up --build
```
Orchestrator runs on port 8000; Streamlit Dashboard runs on port 8501.
