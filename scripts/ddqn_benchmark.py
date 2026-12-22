"""Collect validation experience, train once, then compare frozen policies."""
import hashlib
import json
import os
import sys
from datetime import datetime
from urllib.request import urlopen

from windows_launcher import API, BACKEND, ROOT, check_assets, run, start

sys.path.insert(0, str(BACKEND))
from experiments.experiment_framework import ddqn_manifest, run_experiment
from experiments.ddqn_report import export


def main():
    if len(sys.argv) != 1:
        raise ValueError("Run without arguments. Each benchmark uses a fresh directory.")
    check_assets(samples=True)
    for split in ("validation", "test"):
        ddqn_manifest(split)
    run(sys.executable, "-c", "import torch, matplotlib")
    root = ROOT / "local_runs" / datetime.now().strftime("ddqn_%Y%m%d_%H%M%S")
    policy_dir = root / "policy"
    policy_dir.mkdir(parents=True)
    policy = policy_dir / "ddqn.pt"
    os.environ["EDGE_DDQN_FOLDER"] = policy_dir.as_posix()
    print("Saving results in", root)
    for mode in ("ddqn_train", "ddqn200"):
        collecting = mode == "ddqn_train"
        folder = root / mode
        os.environ["EDGE_DDQN_POLICY"] = "collect" if collecting else "/policy/ddqn.pt"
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
            print("Open", folder / "comparison" / "paired.sps", "or the six PNG charts alongside it.")


if __name__ == "__main__":
    main()
