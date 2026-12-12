# Fault Injection Validation

**Overall status: PASS** for the tested cases. Evidence is from one Docker Desktop host and one target edge container; it does not represent multi-host or physical-edge validation.

## Results

| Fault | Injection and observation | Inference / recovery result |
|---|---|---|
| CPU | A bounded CPU-bound process ran inside `edge-node-1-low`. Container CPU rose from 0% to 99.47%. | Accepted ResNet18 neural-network inference overlapped pressure; task completed. |
| RAM | A touched 256 MiB allocation was held inside `edge-node-1-low`. Container memory rose from 972 MiB to 1.198 GiB of 2 GiB. | Accepted ResNet18 neural-network inference overlapped pressure; task completed. |
| Network | `tc netem` applied 250 ms egress delay, 50 ms variation, and 3% random packet loss on `eth0`. The qdisc counter recorded packet drops. | Accepted actual inference overlapped shaping; task completed. The qdisc returned to `noqueue` in cleanup. |
| Container stop | A live termination test stopped the selected edge node and observed a `MIGRATE` to `edge-node-3`. | Valid inference completed after 15,574.96 ms recovery. |

## Method

For CPU and RAM, the harness waits until Docker Engine container statistics confirm the injected resource pressure, then submits the inference. It requires an accepted actual neural-network attempt whose start and result timestamps overlap the confirmed fault interval. The RAM injection is a touched allocation held in the target container, not a host-wide memory claim.

The network scenario records qdisc state before, during, and after injection. It uses Linux `tc netem`; it does not replace telemetry with application-level simulated values. The shaping command runs in a `try/finally` cleanup path, and the final observed qdisc is `noqueue`.

Container-stop evidence is from the existing live recovery suite. It records fault, detection, decision, execution, and valid-result timestamps. Recovery time is measured from the recorded fault to the first valid result.

## Artifacts

- [`os_fault_injection_validation.json`](../edge-ai-orchestrator/experiments/results/research_validation/os_fault_injection_validation.json) — scenario details, timestamps, container statistics, task attempts, qdisc evidence, and container-stop summary.
- [`os_fault_injection_events.csv`](../edge-ai-orchestrator/experiments/results/research_validation/os_fault_injection_events.csv) — event-level rows for analysis.
- [`container_termination/live-20261212T161021Z.json`](../edge-ai-orchestrator/experiments/results/research_validation/container_termination/live-20261212T161021Z.json) — full recovery-suite evidence.

## Limits

These checks use one target container on a shared Docker host. The CPU and memory scenarios each use one short pressure interval. Network shaping covers egress on the target container interface. The measured detection timestamp comes from Docker statistics, not a learned risk predictor. The container-stop migration test is a separate test run and its recovery time should not be interpreted as the recovery time for the CPU, RAM, or network cases.
