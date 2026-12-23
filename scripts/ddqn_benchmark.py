"""Collect validation experience, train once, then compare frozen policies."""
import argparse
import hashlib
from pathlib import Path
import shutil
import json
import os
import sys
from urllib.request import urlopen

if __package__:
    from .local_runs import CACHE, PAPER, new_run
    from .windows_launcher import API, BACKEND, ROOT, check_assets, run, start
else:
    from local_runs import CACHE, PAPER, new_run
    from windows_launcher import API, BACKEND, ROOT, check_assets, run, start

sys.path.insert(0, str(BACKEND))
from experiments.experiment_framework import ddqn_manifest, run_experiment
from experiments.ddqn_report import export


def main():
    parser = argparse.ArgumentParser(description="PreGAN+ frozen Docker adaptation vs Risk-Aware Double DQN")
    parser.add_argument("--checkpoint", type=Path, help="Reuse a trusted validation-trained DDQN .pt file")
    args = parser.parse_args()
    if args.checkpoint:
        from orchestrator.scheduler.ddqn import DoubleDQNScheduler
        DoubleDQNScheduler(None, args.checkpoint)
    from orchestrator.scheduler.preganplus_frozen import WEIGHTS, FROZEN_SHA256
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != FROZEN_SHA256:
        raise ValueError("The pinned PreGAN+ tensors are missing or changed. Restore the project checkout.")
    check_assets(samples=True)
    for split in (("test",) if args.checkpoint else ("validation", "test")):
        ddqn_manifest(split)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / CACHE / "matplotlib"))
    run(sys.executable, "-c", "import torch, matplotlib")
    destination = ROOT / "local_runs" / PAPER
    with new_run(ROOT, PAPER) as staging:
        print("Results will replace", destination, "after validation and export.")
        compare(staging, args.checkpoint)
    print("Open", destination / "ddqn200/comparison/paired.sps", "or the six PNG charts alongside it.")


def compare(root, checkpoint):
    # Docker Desktop can lock a bind mount. Keep it out of the replaceable tree.
    runtime = ROOT / CACHE / "runtime-policy"
    runtime.mkdir(exist_ok=True)
    policy_dir = root / "policy"
    policy_dir.mkdir(parents=True)
    policy = policy_dir / "ddqn.pt"
    os.environ["EDGE_DDQN_FOLDER"] = runtime.as_posix()
    modes = ("ddqn_train", "ddqn200")
    if checkpoint:
        shutil.copyfile(checkpoint, policy)
        modes = ("ddqn200",)
        print("Reusing the frozen DDQN from", checkpoint)
    for mode in modes:
        collecting = mode == "ddqn_train"
        folder = root / mode
        os.environ["EDGE_DDQN_POLICY"] = "collect" if collecting else "/policy/ddqn.pt"
        os.environ["EDGE_PREGANPLUS"] = "0" if collecting else "1"
        if not collecting:
            shutil.copyfile(policy, runtime / "ddqn.pt.tmp")
            (runtime / "ddqn.pt.tmp").replace(runtime / "ddqn.pt")
        start(samples=True, ddqn=True)
        if not collecting:
            digest = hashlib.sha256(policy.read_bytes()).hexdigest()
            with urlopen(API + "/health", timeout=5) as response:
                if json.load(response).get("policy_sha256") != digest:
                    raise RuntimeError("The API did not load the newly trained policy")
        report = run_experiment(mode=mode, output_dir=str(folder), base_url=API, record_telemetry=True)
        if report["status"] != "PASS":
            raise RuntimeError(f"Failed integrity checks for {mode}")
        if collecting:
            run(sys.executable, "-m", "experiments.train_ddqn", str(folder), str(policy))
        else:
            if json.loads((folder / "experiment_metadata.json").read_text())["policy_sha256"] != digest:
                raise RuntimeError("Results do not match the expected frozen policy")
            export(folder)
            print("PreGAN+ frozen adaptation activity:",
                  json.loads((folder / "experiment_metadata.json").read_text())["preganplus_transfer"])


if __name__ == "__main__":
    main()
