# Remaining Publication Gaps

The current artifacts establish that several code paths work and that the recorded outputs are reproducible on this host. They do not establish a publication-grade comparison or validated learned failure predictor.

## Blocking gaps

1. **No trained risk predictor.** The smoke collector has four unlabeled observations. Collect a longer, deliberately varied set of real outcomes, resolve labels, split by time, train, and evaluate on a held-out period before claiming prediction quality.
2. **Scheduler sample is exploratory.** The controlled comparison has five paired seeds and one task per algorithm per block under normal conditions. Increase independent blocks and workload sizes, add fault scenarios, and use predeclared statistical comparisons with uncertainty intervals.
3. **No SPSS execution.** The wide-format CSV is available, but IBM SPSS was not installed or invoked. Execute and archive the syntax/results in SPSS or document a reproducible alternative analysis environment.
4. **Resource outcomes are not comprehensively instrumented in scheduler runs.** Initial and final node/container snapshots exist, but per-run CPU and RAM time-series summaries are absent. Collect them consistently for each algorithm.

## Scope and generalization limits

- The live fault checks run on one Docker Desktop/WSL2 host and one target container. Repeat across machines, physical edge devices, and repeated trials; vary pressure magnitude, duration, concurrent load, link direction, and loss/latency profiles.
- The container-stop migration validation is one successful recovery trace. Repeat recovery trials and report distributions, failures, and confidence intervals.
- The dataset pass re-evaluates existing checkpoints on the official 3,669-image test split; it does not reproduce training or establish robustness to distribution shift, corruption, or a separate dataset.
- The four-policy UI benchmark confirms a functional path with one task per policy. It is a smoke test and must not be combined with the five-seed controlled scheduler dataset as if they were one experiment.
- The scheduler smoke run has zero recovery events. Recovery success and recovery-time fields are missing by design, not zero-valued outcomes.

## Before making publication claims

Freeze a protocol with workloads, hypotheses, primary metrics, seeds, sample-size rationale, and exclusions. Run enough randomized paired blocks across normal and faulted scenarios; preserve task-level raw data and nulls; report confidence intervals and appropriate paired tests. Publish exact environment and model/data hashes, scripts, complete metric definitions, and all failed or excluded trials. Keep risk-predictor claims separate until temporal held-out evaluation is complete.
