"""Windows launcher shared by the two root batch files."""

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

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
            paths = [EVAL / row["image_path"] for row in csv.DictReader(f)]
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


def start(samples):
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
    db = BACKEND / "orchestrator_state_runtime.db"
    if not db.exists():
        db.touch()
    if not db.is_file():
        raise RuntimeError(
            f"Expected SQLite file at {db}. Check the Docker bind mount."
        )
    compose = ["docker", "compose", "-f", "docker-compose.yml"]
    gpu = os.getenv("EDGE_GPU", "auto").lower()
    if gpu == "auto":
        gpu = "1" if shutil.which("nvidia-smi") else "0"
    if gpu == "0":
        print("Using CPU mode.")
        compose.extend(["-f", "compose.cpu.yml"])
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
    npm = shutil.which("npm.cmd")
    if npm:
        if not (ROOT / "node_modules/.bin/tsx.cmd").exists():
            subprocess.run([npm, "ci", "--legacy-peer-deps"], cwd=ROOT, check=True)
        try:
            with urlopen("http://127.0.0.1:3000/api/health", timeout=2) as r:
                if json.load(r).get("status") != "healthy":
                    raise RuntimeError("Port 3000 is already in use.")
        except ConnectionRefusedError:
            launch_web()
        except OSError as exc:
            if isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
                launch_web()
            else:
                raise
        for _ in range(60):
            try:
                with urlopen(
                    "http://127.0.0.1:3000/api/orchestrator/state", timeout=3
                ) as r:
                    if len(json.load(r).get("nodes", [])) >= 3:
                        print("React http://localhost:3000")
                        break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError(
                "React proxy did not reach the API. Check port 3000 and Node.js."
            )
    else:
        print("Install Node.js 22.12+ for the optional React dashboard.")


def launch_web():
    subprocess.Popen(
        ["cmd.exe", "/d", "/k", "npm run dev"],
        cwd=ROOT,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        env={**os.environ, "PYTHON_ORCHESTRATOR_URL": API},
    )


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
        ROOT / "analysis/SPSS/final_600/convert_to_wide.py",
        "--long",
        folder / "run_metrics_long.csv",
        "--wide",
        folder / "edge_ai_spss_wide.csv",
        "--dict",
        folder / "variable_dictionary.csv",
        "--sps",
        folder / "edge_ai_analysis.sps",
    )


def benchmark():
    folder = ROOT / "local_runs" / datetime.now().strftime("pilot_200_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print("Saving benchmark to", folder, flush=True)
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
        folder,
    )
    export(folder)
    print("200 runs validated. Results and SPSS files:", folder)


if __name__ == "__main__":
    samples = "--samples" in sys.argv
    try:
        start(samples)
        if samples:
            benchmark()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Launcher stopped: {error}")
