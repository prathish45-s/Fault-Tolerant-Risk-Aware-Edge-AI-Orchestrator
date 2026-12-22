# PreGAN+ author-supplied framework traces

[Source arrays](https://github.com/imperial-qore/PreGANPlus/tree/7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff/recovery/PreGANSrc/data/framework) · [logging code](https://github.com/imperial-qore/PreGANPlus/blob/7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff/stats/Stats.py#L17-L50) · [paper](https://doi.org/10.1109/TMC.2023.3330679)

Each table preserves the original row order and values. Filter initialization = 0 for analysis. The all-zero first row is the logger's initializer. This leaves 201 successive snapshots, each with 16 rows. Indices start at zero. The time table lists CPU, RAM and disk in the upstream scale. The schedule table lists the raw scheduler cache matrix by container and host. These are dependent snapshots. They lack policy identifiers, task outcomes, timestamps and recovery events needed for a head-to-head comparison. The files do not establish which policy generated each snapshot or whether these were the exact runs used for a published figure.

Use for workload description or explicitly labelled trace replay. Do not count placements as migrations, convert snapshots to trial observations or pair them with Docker runs. No Pi hardware is needed to inspect these files.

Reproduce with Git, Python and NumPy. Clone https://github.com/imperial-qore/PreGANPlus then run
`python export.py PATH_TO_CLONE`. The script reads pinned Git objects. SHA256SUMS covers the original .npy files and scheduling CSV. Upstream license included.

Published context only (Tuli, Casale and Jennings, 2024, Fig. 11 discussion). The authors report 5.68% SLO violations and reductions of up to 7% in response time and 13.9% in migrations against their own comparators. The reductions are relative changes. Never substitute them for absolute milliseconds or counts.

## Separate upstream scheduling training data

[Original 200-row file](https://github.com/imperial-qore/PreGANPlus/blob/7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff/scheduler/BaGTI/datasets/framework/energy_latency_16_scheduling.csv) · [column construction](https://github.com/imperial-qore/PreGANPlus/blob/7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff/stats/Stats.py#L251-L270) · [response definition](https://github.com/imperial-qore/PreGANPlus/blob/7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff/stats/Stats.py#L104-L105)

The headerless energy_latency_16_scheduling.csv is byte-identical to upstream. Its 50 columns are 16 host CPU values, 16 container apparent IPS values, 16 allocations, then next-interval energy and average response targets. These are scheduler training examples, with no per-row policy or experimental replicate identifiers. No alignment with the two snapshot tables is assumed.

interval_audit.csv uses one-based file line numbers and preserves raw targets. There are 20 physically invalid negative response values, 56 zeros (the logger uses zero when there are no completed containers), and 124 positive values. The cause of the negatives is unverified. Do not silently clip them or use the positive subset as a result. No time conversion was applied. These values cannot establish PreGAN+ performance on the project's workloads.
