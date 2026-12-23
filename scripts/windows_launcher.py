"""Windows launcher shared by the two root batch files."""

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

if __package__:
    from .local_runs import CACHE, PILOT, new_run
else:
    from local_runs import CACHE, PILOT, new_run

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "edge-ai-orchestrator"
EVAL = BACKEND / "experiments/results/dataset_evaluation"
API = "http://127.0.0.1:8000"
SEEDS = list(map(str, range(10)))


def run(*args, **kwargs):
    subprocess.run(args, check=True, cwd=BACKEND, **kwargs)


def check_assets(samples):
    registry = json.loads(
        (BACKEND / "config/models_registry.json").read_text(encoding="utf8")
    )
    missing = [
        m["checkpoint_location"]
        for m in registry["models"]
        if m.get("checkpoint_location")
        and not (BACKEND / m["checkpoint_location"]).is_file()
    ]
    if missing:
        print("Missing model files:", *missing, sep="\n")
        if samples:
            raise RuntimeError("Prepare the Oxford Pet checkpoints first. See README.")
        print("Dashboards can start, but trained inference needs these files.")
    if samples:
        with (EVAL / "test_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            paths = [EVAL / row["image_path"].replace(chr(92), os.sep) for row in csv.DictReader(f)]
        if len(paths) < 12 or not all(p.is_file() for p in paths):
            raise RuntimeError(
                "Restore the Oxford Pet test images listed in test_manifest.csv."
            )


def ready():
    try:
        with urlopen(API + "/state", timeout=3) as r:
            state = json.load(r)
        online = {
            n["nodeId"]
            for n in state["nodes"] + [state["cloudWorker"]]
            if n and n.get("isAvailable")
        }
        with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as r:
            return r.read().strip() == b"ok" and online >= {
                "edge-node-1",
                "edge-node-2",
                "edge-node-3",
                "cloud-worker-1",
            }
    except (OSError, ValueError, KeyError, TypeError):
        return False


def start(samples, *, ddqn=False):
    driver = subprocess.check_output(
        ["docker", "info", "--format", "{{.CgroupDriver}}"], text=True
    ).strip()
    if samples and driver == "none":
        raise RuntimeError(
            "Benchmark requires Docker Linux containers with cgroup limits."
        )
    check_assets(samples)
    if samples:
        run(sys.executable, "-c", "import requests, psutil")
        if not ddqn:
            check_export_dependencies()
    db = BACKEND / "orchestrator_state_runtime.db"
    if not db.exists():
        db.touch()
    if not db.is_file():
        raise RuntimeError(
            f"Expected SQLite file at {db}. Check the Docker bind mount."
        )
    compose = ["docker", "compose", "-f", "docker-compose.yml"]
    if os.getenv("EDGE_PERFORMANCE", "0") == "1":
        print("Using the low-latency performance profile.")
        compose.extend(["-f", "compose.performance.yml"])
    gpu = os.getenv("EDGE_GPU", "auto").lower()
    if gpu == "auto":
        gpu = "1" if shutil.which("nvidia-smi") else "0"
    if gpu == "0":
        print("Using CPU mode.")
        compose.extend(["-f", "compose.cpu.yml"])
    deployed = os.getenv("EDGE_DDQN_CHECKPOINT") if not samples else None
    if deployed:
        checkpoint = Path(deployed).resolve(strict=True)
        if not checkpoint.is_file() or checkpoint.name != "ddqn.pt" or checkpoint.parent.name != "policy":
            raise ValueError("Select the generated policy/ddqn.pt checkpoint")
        os.environ["EDGE_DDQN_FOLDER"] = checkpoint.parent.as_posix()
        os.environ["EDGE_DDQN_POLICY"] = "/policy/ddqn.pt"
    if ddqn or deployed:
        compose.extend(["-f", "compose.ddqn.yml"])
    run(*compose, "up", "-d", "--build", "--force-recreate")
    for _ in range(120):
        if ready():
            break
        time.sleep(2)
    else:
        raise RuntimeError(
            "Workers or Streamlit unavailable. Check docker compose logs."
        )
    print("Streamlit http://localhost:8501  |  API http://localhost:8000/docs")
    if ddqn:
        return
    try:
        start_web()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(
            f"Optional React dashboard unavailable: {exc}. Use Streamlit on port 8501."
        )


def web_ready(port):
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/orchestrator/state", timeout=2) as r:
            state = json.load(r)
            return isinstance(state, dict) and len(state.get("nodes") or []) >= 3
    except (OSError, ValueError, TypeError):
        return False


def start_web():
    npm = shutil.which("npm.cmd")
    if not npm:
        print("Install Node.js 22.12+ for the optional React dashboard.")
        return
    for port in range(3000, 3011):
        if web_ready(port):
            print(f"React http://localhost:{port}")
            return
        with socket.socket() as probe:
            try:
                probe.bind(("0.0.0.0", port))
                break
            except OSError:
                print(f"Port {port} unavailable. Trying another port.")
    else:
        raise RuntimeError("No free React port in 3000-3010")
    if not (ROOT / "node_modules/.bin/tsx.cmd").exists():
        subprocess.run([npm, "ci", "--legacy-peer-deps"], cwd=ROOT, check=True)
    launch_web(port)
    for _ in range(45):
        if web_ready(port):
            print(f"React http://localhost:{port}")
            return
        time.sleep(1)
    raise RuntimeError(f"React on port {port} could not reach the API")


def launch_web(port):
    subprocess.Popen(
        ["cmd.exe", "/d", "/k", "npm run dev"],
        cwd=ROOT,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        env={**os.environ, "PORT": str(port), "PYTHON_ORCHESTRATOR_URL": API},
    )


def check_export_dependencies():
    import importlib.util

    missing = [
        pkg
        for pkg in ("pandas", "matplotlib", "pyreadstat")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        if sys.prefix == sys.base_prefix:
            raise RuntimeError(
                "Install missing packages with python -m pip install "
                + " ".join(missing)
            )
        run(sys.executable, "-m", "pip", "install", *missing)
    run(sys.executable, "-c", "import pandas, matplotlib, pyreadstat")


def export(folder):
    report = json.loads(
        (folder / "integrity_validation.json").read_text(encoding="utf8")
    )
    if (
        report["status"],
        report["run_count"],
        report["matched_blocks"],
        report["total_logical_tasks"],
    ) != ("PASS", 200, 50, 2400):
        raise RuntimeError("Unexpected benchmark validation results.")
    run(
        sys.executable,
        ROOT / "analysis/SPSS/final_200/convert_to_wide.py",
        "--long",
        folder / "run_metrics_long.csv",
        "--wide",
        folder / "edge_ai_spss_wide.csv",
        "--dict",
        folder / "variable_dictionary.csv",
        "--sps",
        folder / "edge_ai_analysis.sps",
    )

    run(
        sys.executable, ROOT / "analysis/SPSS/comparison/generate.py", "--pilot", folder
    )


def benchmark():
    with new_run(ROOT, PILOT) as staging:
        start(samples=True)
        run(
            sys.executable,
            "-u",
            "experiments/experiment_framework.py",
            "--api",
            API,
            "--seeds",
            *SEEDS,
            "--tasks",
            "12",
            "--output-dir",
            staging,
        )
        export(staging)
    return ROOT / "local_runs" / PILOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--samples", action="store_true")
    modes.add_argument("--export-only", type=Path, metavar="PILOT_FOLDER")
    args = parser.parse_args()
    try:
        if args.export_only or args.samples:
            os.environ.setdefault("MPLCONFIGDIR", str(ROOT / CACHE / "matplotlib"))
            if args.export_only:
                check_export_dependencies()
                folder = args.export_only.resolve()
                export(folder)
            else:
                folder = benchmark()
            print("Open the updated graphs:", folder / "comparison/six_graphs.spv")
            print("200 runs validated. Results and SPSS files:", folder)
        else:
            start(samples=False)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Launcher stopped: {error}")
