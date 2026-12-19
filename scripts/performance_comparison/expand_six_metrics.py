"""Definitions of the six comparison metrics."""

from simulated_comparison import METRICS as ORIGINAL_METRICS


RECOVERY = "recovery_time_ms"
THROUGHPUT = "throughput_tasks_per_sec"
METRICS = {
    **ORIGINAL_METRICS,
    "mean_inference_latency_ms": ("Mean inference latency (ms)", "Hypothetical lognormal draw, arithmetic mean 45 ms and CV 0.40, capped at the simulated end-to-end response."),
    THROUGHPUT: ("Throughput (tasks/s)", "Assume 12 completions per run and divide by simulated duration: end-to-end response in seconds plus a lognormal overhead with arithmetic mean 1.6 s and CV 0.50."),
    RECOVERY: ("Successful fault recovery time (ms)", "Hypothetical lognormal draw, arithmetic mean 4500 ms and CV 0.25, conditional on S5 only."),
}
