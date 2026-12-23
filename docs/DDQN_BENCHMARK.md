# PreGAN+ and Risk-Aware Double DQN on Docker

**Research question.** How does Risk-Aware Double DQN compare with a frozen Docker adaptation of PreGAN+ on identical inference workloads and fault targets? Check accuracy, completion and recovery outcomes alongside latency. Report this as a comparison of two systems. Differences include placement, model selection, recovery and computational overhead. Save all outcomes.

## Windows quick start

Use the repository root and Docker Desktop in Linux container mode. Follow the [root setup](../README.md) for Python 3.10–3.12 and Docker Compose 2.30+. Keep your existing Oxford-IIIT Pet downloads and both trained classifiers when switching branches. The manifests alone do not contain the images. If you need to recreate the classifiers and datasets, run the preparation command in Step 2 of the README first. It trains and evaluates both classifiers and updates the manifests and model profiles.

From PowerShell with the virtual environment activated, run

```powershell
# Only for CPU-only Docker. Omit when GPU support is configured.
$env:EDGE_GPU = "0"
.\run_project_performance_comparison.bat
```

To skip collection and training, choose your existing validation-trained checkpoint. The example reuses the previous successful comparison. For older runs, choose the checkpoint path from the first command.

```powershell
Get-ChildItem .\local_runs -Filter ddqn.pt -Recurse
.\run_project_performance_comparison.bat --checkpoint ".\local_runs\preganplus_vs_ddqn\policy\ddqn.pt"
```

This copies the checkpoint to the new run. Both systems still need fresh measurements with matched test workloads. Do not use previously reported graph values as trial rows.

The launcher uses the performance profile, recreates the project containers for each phase, resets runtime state and injects faults, including stopping a worker. Finish other work on this stack first. Leave the host idle. The ordinary project and pilot launchers remain available. The benchmark replaces `local_runs/preganplus_vs_ddqn/` only after a successful validation and report export. It automatically retires older generated comparison folders. If a run fails, the previous completed results remain available. Archive important runs outside `local_runs` before starting again, including the training records when reusing a checkpoint. A checkpoint-only run keeps a copy of the model and omits the earlier training folder.

1. **Explore if training.** ddqn_train uses ten seeds (1000–1009) in S1–S5 on validation images only. Each of the 50 runs submits 12 tasks. A reproducible hash of the block and task position picks an eligible edge action. Each placement records its observation, mask and action in checkpoints/completed_runs.jsonl.
2. **Learn if training.** The trainer uses only the validated exploration ledger. Each task links to the next dispatch in its run, in submission order. Its eventual outcome determines its reward. Overlapping executions can produce delayed feedback. Forced cloud fallback is outside the six actions and ends a segment. Failures are retained. Training requires coverage of all six actions. The frozen policy/ddqn.pt stores hashes, action counts and training settings.
3. **Evaluate.** ddqn200 uses test images and seeds 3000–3019. Each of 5 scenarios × 20 seeds generates one workload run twice in randomized order. This gives 100 pairs, 200 evaluation runs and 2,400 task submissions. Only PREGAN_PLUS_FROZEN and RISK_AWARE_DDQN participate. Neither network updates its weights during evaluation. The harness checks workload identity, S5 targets, algorithm registration, policy identity and measured inference records. Compare the policy hash in experiment_metadata.json with Get-FileHash on policy/ddqn.pt.
4. **Report.** ddqn200/comparison contains paired.csv, seed_response.csv, paired.sps, baseline_activity.json and six PNGs. Run the syntax in SPSS or PSPP to generate statistical output. It includes the data. To rebuild this export from validated results, run the following from edge-ai-orchestrator, replacing TIMESTAMP with the actual run suffix.

```powershell
python -m experiments.ddqn_report ..\local_runs\preganplus_vs_ddqn\ddqn200
```

To use the trained policy later, from the repository root run

```powershell
$env:EDGE_DDQN_CHECKPOINT = (Resolve-Path .\local_runs\preganplus_vs_ddqn\policy\ddqn.pt).Path
.\run_project_performance.bat
```

Choose Risk-aware Double DQN in React Inference Studio or RISK_AWARE_DDQN in Streamlit. The API exposes the supported algorithms and policy hash at /health. The default scheduler remains PROPOSED_RISK_AWARE. Only use trusted checkpoints. The dedicated policy directory is mounted read-only. Remove the environment variable to return to the default launch configuration.

## Double DQN architecture and calculation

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

The observation concatenates 10 features for each of three workers × MobileNetV3-Small or ResNet18. CPU and RAM fractions, network delay, queue depth, risk, predicted finish, remaining deadline, validation accuracy margin, requested model and eligibility describe each action. Missing, offline or critical workers and models outside memory or accuracy requirements are excluded. Finish time includes queue, network and model estimates. If every eligible pair is predicted late, deadline filtering relaxes and the decision is marked best effort. The cloud is a separate safety path. Double DQN learns initial placement. Its existing risk-based recovery code remains active internally.

Reward for an accepted inference is 1 + 0.5 × correct − 0.5 × min(response/deadline, 2) − missed_deadline − 0.25 × recovery_attempt. Indicators are binary. A failed task receives −2. The recovery indicator covers retries or multiple attempts. These are design choices, fixed before evaluation.

A 60 → 64 → 32 → 6 network uses ReLU hidden layers. The online network selects the eligible next action with maximum Q. The target network evaluates that action. Terminal transitions use reward alone. The discount is 0.9. Adam uses a 0.001 learning rate and 500 updates with uniform replay batches of 32, Huber loss, gradient norm limit 5, target synchronization every 25 updates and seed 42. This is offline learning with a fixed collection policy. It does not establish online adaptation.

## Statistical interpretation

S1 is normal load, S2 CPU overload, S3 RAM pressure, S4 network degradation and S5 a worker stop after the first four submissions. In S5 the same worker is stopped in each pair, rotated by seed. It may have no tasks when stopped. Report the fraction of runs with affected tasks and recovery success alongside recovery time.

- Primary endpoint is mean end-to-end response of completed tasks. Compute DDQN minus the PreGAN+ adaptation within each block, then average the five scenarios equally within each complete seed. The last paired t-test in paired.sps gives an unadjusted two-sided 95% interval over up to 20 seed differences. Negative favors DDQN. Report omitted seeds and check the difference distribution and independence assumption. Include completion and classification accuracy as safeguards against selection bias. The five per-scenario tests are exploratory.
- Secondary metrics cover inference execution time, SLA violations including failures, migration action count, throughput and mean successful recovery time. The charts show available run means and counts. No successful recovery means missing recovery time. The groups with successful recovery can differ. Avoid a causal recovery-speed claim from these conditional averages. Inspect task_events.csv, recovery_events.csv and run_metrics_long.csv before interpreting them.
- This is a single host using container resource limits. One trained policy does not measure training-seed variability. For stronger evidence, repeat with independently trained policies, predefine the effect size that matters, and estimate power using observed paired variability. Keep an independent final workload for any retuning.

## What the PreGAN+ arm measures

The [paper](https://doi.org/10.1109/TMC.2023.3330679) §4.1 uses 16 Raspberry Pi 4B devices running DeFog. It averages five runs of 100 intervals. Keep those published results in a separate literature table. The Docker benchmark uses the [authors’ released simulator checkpoints](https://github.com/imperial-qore/PreGANPlus/tree/7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff/recovery/PreGANSrc/checkpointsplus) in an adaptation with fixed weights. It does not reproduce the paper's hardware, online GAN training, semi-supervised encoder tuning or live container migration.

- Three real workers occupy the first three host slots. Thirteen unused host columns are masked at selection and unused task slots are zero-padded. Only a live worker with an executable model meeting the RAM and validation accuracy constraints is eligible. The baseline retains the requested classifier where feasible. A separate best-effort cloud fallback is logged when no edge choice exists.
- GOBI optimizes the current task's row using the released energy/latency network, the 0.8/0.2 objective, AdamW and one-hot projection. A deterministic block-and-task hash initializes the destination. Already assigned rows provide context. Nominal classifier GFLOPs divided by the largest supported model's GFLOPs approximate relative demand because Docker does not expose per-task instructions per second.
- The graph-attention Transformer receives three consecutive scheduling snapshots of CPU, RAM and active payload MiB per host, normalized by the upstream simulator training maxima. The first snapshot is repeated until three are available. Payload size is a storage proxy for in-memory image tasks. Neither that proxy nor the observation timescale equals the source simulator's. Host identities and the observation window reset after each run.
- An alert on an active host slot invokes the released generator and discriminator. If the generator wins, the implementation decodes its proposed row. The upstream recovery code instead re-reads the original row at this point. An accepted schedule may relocate a waiting task on an alerted host once, if the new host is feasible and unaffected. Running inference cannot be transferred in flight. Failed tasks are resubmitted through the baseline placement code.
- Check baseline_activity.json before making claims. It records counts of initial placement requests, fallbacks, requests with alerts, accepted GAN schedules, changed initial destinations and preemptive queued moves. If there were no changes, report that decisions effectively followed GOBI for that workload. Do not attribute an effect to the GAN. The transferred policy may face distribution shift and has no Docker-specific training, whereas DDQN trains on local validation workloads.
- Initial placement traces and policy fingerprints are in checkpoints/completed_runs.jsonl and experiment_metadata.json. The training weights and the data behind the [reference audit](../analysis/preganplus_reference/README.md) are distinct from experimental outcomes. No upstream training row is used as a performance sample.

## Rebuild the baseline bundle

The included compressed NumPy archive contains only state tensors from the GOBI, Transformer, generator and discriminator checkpoints and the normalization vector. The source revision and SHA-256 digests are pinned in [pack_weights.py](../analysis/preganplus_reference/pack_weights.py). The upstream BSD license is distributed with the bundle. To inspect or regenerate it from the repository root with NumPy 2 and PyTorch 2.6 or newer, run

```powershell
git clone https://github.com/imperial-qore/PreGANPlus.git ../PreGANPlus
python analysis/preganplus_reference/pack_weights.py ../PreGANPlus rebuilt.npz
```

The normal launcher uses the checked-in archive and verifies its digest. It needs no clone or live access to the upstream repository.
