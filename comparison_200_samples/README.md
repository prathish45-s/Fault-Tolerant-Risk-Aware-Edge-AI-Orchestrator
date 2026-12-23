# Historical Docker measurements only

historical_proposed_only.csv preserves the 200 rows labelled measured_docker_run and Proposed from the original comparison on main at 76d0206. The group number, synthetic normalization and composite score have been removed. These records predate DDQN. The original mixed export is archived under analysis/archive/hypothetical for audit only.

Run run_project_performance_comparison.bat to train a new policy and measure the frozen Docker adaptation of PreGAN+ and Risk-Aware Double DQN in matched pairs. Results go into the fixed `local_runs/preganplus_vs_ddqn/ddqn200/comparison` folder after validation. Do not merge historical, exploration or upstream training data into the evaluation.
