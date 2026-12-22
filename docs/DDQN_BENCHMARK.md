# Test learned placement without Raspberry Pi hardware

**Research question.** On this Docker testbed, does constrained Double DQN reduce end-to-end response time against the existing risk-aware scheduler under the same fault recovery rules? Check accuracy, completion and recovery outcomes alongside latency. A learned policy can perform worse. Save all outcomes.

## Windows quick start

Use the repository root and Docker Desktop in Linux container mode. Follow the [root setup](../README.md) for Python 3.10–3.12 and Docker Compose 2.30+. Keep your existing Oxford-IIIT Pet downloads and both trained classifiers when switching branches. The manifests alone do not contain the images. If you need to recreate the classifiers and datasets, run the preparation command in Step 2 of the README first. It trains and evaluates both classifiers and updates the manifests and model profiles.

From PowerShell with the virtual environment activated, run

```powershell
# Only for CPU-only Docker. Omit when GPU support is configured.
$env:EDGE_GPU = "0"
.\run_project_performance_comparison.bat
```

The launcher uses the performance profile, recreates the project containers for each phase, resets runtime state and injects faults, including stopping a worker. Finish other work on this stack first. Leave the host idle. The ordinary project and pilot launchers remain available. The benchmark creates a fresh local_runs/ddqn_TIMESTAMP directory. Keep the entire directory for reproducibility. An interrupted invocation leaves its records intact. A new invocation starts over to prevent mixing policies.

1. **Explore.** ddqn_train uses ten seeds (1000–1009) in S1–S5 on validation images only. Each of the 50 runs submits 12 tasks. A reproducible hash of the block and task position picks an eligible edge action. Each placement records its observation, mask and action in checkpoints/completed_runs.jsonl.
2. **Learn.** The trainer uses only the validated exploration ledger. Each task links to the next dispatch in its run, in submission order. Its eventual outcome determines its reward. Overlapping executions can produce delayed feedback. Forced cloud fallback is outside the six actions and ends a segment. Failures are retained. Training requires coverage of all six actions. The frozen policy/ddqn.pt stores hashes, action counts and training settings.
3. **Evaluate.** ddqn200 uses test images and seeds 2000–2019. Each of 5 scenarios × 20 seeds generates one workload run twice in randomized order. This gives 100 pairs, 200 evaluation runs and 2,400 task submissions. No test reward updates the network. The harness checks workload identity, S5 targets, algorithm registration, policy identity and measured inference records. Compare the policy hash in experiment_metadata.json with Get-FileHash on policy/ddqn.pt.
4. **Report.** ddqn200/comparison contains paired.csv, seed_response.csv, paired.sps and six PNGs. Run the syntax in SPSS or PSPP to generate statistical output. It includes the data. To rebuild this export from validated results, run the following from edge-ai-orchestrator, replacing TIMESTAMP with the actual run suffix.

```powershell
python -m experiments.ddqn_report ..\local_runs\ddqn_TIMESTAMP\ddqn200
```

To use the trained policy later, from the repository root run

```powershell
$env:EDGE_DDQN_CHECKPOINT = (Resolve-Path .\local_runs\ddqn_TIMESTAMP\policy\ddqn.pt).Path
.\run_project_performance.bat
```

Choose Risk-aware Double DQN in React Inference Studio or RISK_AWARE_DDQN in Streamlit. The API exposes the supported algorithms and policy hash at /health. The default scheduler remains PROPOSED_RISK_AWARE. Only use trusted checkpoints. The dedicated policy directory is mounted read-only. Remove the environment variable to return to the default launch configuration.

## Architecture and calculation

```mermaid
flowchart TD
  A[Incoming AI task] --> B[CPU, RAM, network delay, queue and active workers]
  B --> C[Rule-based node risk]
  C --> D[Mask infeasible worker and model pairs]
  D -->|Eligible| E[Explore on validation or rank with frozen Double DQN on test]
  D -->|No edge choice| F[Best-effort cloud fallback]
  E --> G[Select worker and model]
  G --> H[PyTorch image inference]
  F --> H
  H --> I[Fault detection and rule-based recovery]
  I --> J[Measured task outcomes]
  J -->|Validation only| K[Reward and offline replay]
  K --> L[Train and freeze policy before testing]
  L --> E
  J -->|Test only| M[Paired comparisons]
```

The observation concatenates 10 features for each of three workers × MobileNetV3-Small or ResNet18. CPU and RAM fractions, network delay, queue depth, risk, predicted finish, remaining deadline, validation accuracy margin, requested model and eligibility describe each action. Missing, offline or critical workers and models outside memory or accuracy requirements are excluded. Finish time includes queue, network and model estimates. If every eligible pair is predicted late, deadline filtering relaxes and the decision is marked best effort. The cloud is a separate safety path. Recovery is shared by both algorithms. Only initial placement is learned.

Reward for an accepted inference is 1 + 0.5 × correct − 0.5 × min(response/deadline, 2) − missed_deadline − 0.25 × recovery_attempt. Indicators are binary. A failed task receives −2. The recovery indicator covers retries or multiple attempts. These are design choices, fixed before evaluation.

A 60 → 64 → 32 → 6 network uses ReLU hidden layers. The online network selects the eligible next action with maximum Q. The target network evaluates that action. Terminal transitions use reward alone. The discount is 0.9. Adam uses a 0.001 learning rate and 500 updates with uniform replay batches of 32, Huber loss, gradient norm limit 5, target synchronization every 25 updates and seed 42. This is offline learning with a fixed collection policy. It does not establish online adaptation.

## Statistical interpretation

S1 is normal load, S2 CPU overload, S3 RAM pressure, S4 network degradation and S5 a worker stop after the first four submissions. In S5 the same worker is stopped in each pair, rotated by seed. It may have no tasks when stopped. Report the fraction of runs with affected tasks and recovery success alongside recovery time.

- Primary endpoint is mean end-to-end response of completed tasks. Compute DDQN minus rules within each block, then average the five scenarios equally within each complete seed. The last paired t-test in paired.sps gives an unadjusted two-sided 95% interval over up to 20 seed differences. Negative favors DDQN. Report omitted seeds and check the difference distribution and independence assumption. Include completion and classification accuracy as safeguards against selection bias. The five per-scenario tests are exploratory.
- Secondary metrics cover inference execution time, SLA violations including failures, migration action count, throughput and mean successful recovery time. The charts show available run means and counts. No successful recovery means missing recovery time. The groups with successful recovery can differ. Avoid a causal recovery-speed claim from these conditional averages. Inspect task_events.csv, recovery_events.csv and run_metrics_long.csv before interpreting them.
- This is a single host using container resource limits. One trained policy does not measure training-seed variability. For stronger evidence, repeat with independently trained policies, predefine the effect size that matters, and estimate power using observed paired variability. Keep an independent final workload for any retuning.

## PreGAN+ evidence

[Paper](https://doi.org/10.1109/TMC.2023.3330679) §4.1 uses 16 Raspberry Pi 4B devices with DeFog applications, five runs and 100 intervals per run. The project uses three Docker edge workers plus cloud fallback with Oxford-IIIT Pet classifiers. See [the pinned author data and audit](../analysis/preganplus_reference/README.md). Keep published aggregates in a separate literature table. Neither upstream intervals nor previously simulated rows are matched trials.

For a direct policy comparison, obtain per-run logs and protocol details from the authors to study reproducibility. To make a paired claim, run both policies with matched workloads and metric definitions on the same platform. A Pi-free alternative is a clearly labelled common simulation with identical host models, workload seeds, failure schedules and metric code. The native simulator and the existing partial port are described in [the reproduction notes](../analysis/preganplus_comparison/LIVE_COMPARISON.md). The corrected selector alone is insufficient to run PreGAN+. No new PreGAN+ trial or superiority result is included here.
