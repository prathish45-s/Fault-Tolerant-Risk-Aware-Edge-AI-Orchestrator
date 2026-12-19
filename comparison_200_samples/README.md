# Seven-metric exploratory comparison

200 measured Proposed observations and 200 simulated PreGAN+ observations.

The overall performance score (OPS) ranges from 0 to 100. For a lower-is-better metric, utility is `100 × r/(r+x)` and for throughput it is `100 × x/(r+x)`. Here `r` is that metric's fixed mean in the previously preserved hypothetical PreGAN+ group, and `x` is the run's metric. Each utility is 50 when `x = r`; group means can differ from 50 because the transform is nonlinear. Equal-weight utilities are averaged over five components for S1–S4 and six for S5. Scores with missing required components are undefined. Higher scores are better. Image classification accuracy is reported separately.

| Metric | PreGAN+ mean | Proposed mean |
| --- | ---: | ---: |
| End-to-end response time (ms) | 356.639 | 115.308 |
| SLA violation rate (%) | 5.208 | 1.958 |
| Recorded migration actions (count) | 0.605 | 0.245 |
| Mean inference latency (ms) | 46.160 | 19.730 |
| Throughput (tasks/s) | 6.678 | 10.508 |
| Successful fault recovery time (ms) | 4479.471 | 2674.424 |
| Overall performance score (0–100) | 57.832 | 75.841 |

Measured image classification accuracy averaged 86.21% across 200 runs with recorded accuracy. The hypothetical baseline has no classification-prediction evidence.

The baseline is hypothetical, score weights are a design choice, and all tests are exploratory. The same normalization is reused for every future optimized run. The score may be sensitive to correlated metrics and recovery missingness.

IBM SPSS output generated: yes. The CSV, SAV, and SPS files are available in `spss/`.


Open `spss/comparison.sav` for the data or `spss/proposed_analysis.spv` for the statistical output. `spss/proposed_analysis.sps` contains the analysis commands.

[Benchmark evidence and normalization](../local_runs/optimized_comparison_runs/run_20261219_121217/comparison/README.md)

Run `run_project_performance_comparison.bat` from the project root to generate a fresh comparison and update this SPSS folder.
