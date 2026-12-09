"""
Benchmark Runner for Edge AI Scheduling Algorithms.
Evaluates:
1. Round Robin
2. Least Loaded
3. Fixed Threshold
4. Proposed Risk-Aware Multi-Action Orchestration

Measures:
- Average inference latency (ms)
- Task completion rate (%)
- Task failure rate (%)
- SLA deadline violation rate (%)
- Average CPU utilization
- Average RAM utilization
- Throughput (tasks/sec)
- Number of migrations / recoveries
- Energy consumption proxy (Joules)
"""

import sys
import os
import json
import random
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from orchestrator.api.app import OrchestratorService
from orchestrator.task_manager.models import SchedulingAlgorithm

def run_evaluation(num_tasks: int = 50, seed: int = 42):
    print("=" * 80)
    print("EDGE-AI ORCHESTRATOR: EXPERIMENTAL BASELINE EVALUATION")
    print(f"Total Tasks per Algorithm: {num_tasks} | Random Seed: {seed}")
    print("=" * 80)

    service = OrchestratorService()
    results = service.run_benchmark(num_tasks=num_tasks, seed=seed)

    header = f"{'Algorithm':<26} | {'Comp%':<7} | {'Fail%':<7} | {'SLA Viol%':<10} | {'Avg Lat(ms)':<12} | {'Energy(J)':<10} | {'Recoveries':<10}"
    print(header)
    print("-" * len(header))

    for algo_name, metrics in results.items():
        comp_pct = f"{metrics['completion_rate_pct']:.1f}%"
        fail_pct = f"{(metrics['failed']/metrics['total_tasks'])*100.0:.1f}%"
        sla_pct = f"{metrics['sla_violation_rate_pct']:.1f}%"
        lat = f"{metrics['avg_latency_ms']:.1f}"
        eng = f"{metrics['avg_energy_joules']:.3f}"
        rec = f"{metrics['migrations_or_recoveries']}"

        print(f"{algo_name:<26} | {comp_pct:<7} | {fail_pct:<7} | {sla_pct:<10} | {lat:<12} | {eng:<10} | {rec:<10}")

    print("=" * 80)
    
    # Save output to experiments/results.json
    out_file = os.path.join(current_dir, "results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results successfully saved to {out_file}\n")
    return results

if __name__ == "__main__":
    run_evaluation(num_tasks=40, seed=123)
