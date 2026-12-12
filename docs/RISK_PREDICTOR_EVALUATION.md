# Risk Predictor Evaluation

**Status: BLOCKED — no trained ML predictor is available to evaluate.** The rule-based risk engine remains the active decision source. No precision, recall, F1, AUROC, calibration, or lead-time result is claimed for ML.

## Data collection status

The live collector reads timestamped node state and execution events. Its initial schema smoke run recorded four observations: `edge-node-1`, `edge-node-2`, `edge-node-3`, and `cloud-worker-1`. All four target labels are null because the five-second observation horizon contained neither a qualifying failure nor an accepted inference outcome. Null means unknown, not a negative label.

The collected features are CPU percentage and trend, RAM percentage and trend, measured network latency, queue length, active tasks, and consecutive failures. Temperature and battery are excluded because their current sources are simulated. Current availability and the existing rule-generated risk score are not predictor input features.

The target is a future node failure or failure-counter increase, or an observed accepted inference SLA violation during the future horizon. A negative requires the node to remain available and at least one accepted inference to complete within its deadline. Observations without sufficient outcome evidence remain unlabeled.

## Artifacts

- [`risk_collector_schema_smoke_final.jsonl`](../edge-ai-orchestrator/experiments/results/research_validation/risk_collector_schema_smoke_final.jsonl) — four live node observations.
- [`risk_collector_schema_smoke_final.jsonl.config.json`](../edge-ai-orchestrator/experiments/results/research_validation/risk_collector_schema_smoke_final.jsonl.config.json) — feature definitions, horizon, and label rules.
- [`collect_risk_training_data.py`](../edge-ai-orchestrator/experiments/collect_risk_training_data.py) — live collection implementation.

## Evaluation gate

Training remains blocked until the dataset includes enough resolved positive and negative outcomes across nodes and time. Data must be split chronologically before fitting; overlapping time windows must not cross train, validation, or test boundaries. The held-out evaluation should report class prevalence, precision, recall, F1, AUROC and PR-AUC, calibration, false-alarm rate, and lead time, with uncertainty intervals and a comparison to the existing rule baseline. Only then should model integration be considered.
