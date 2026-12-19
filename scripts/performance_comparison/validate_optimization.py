"""Configure the isolated optimized Docker benchmark."""

import json
from pathlib import Path
import subprocess

import run_proposed as runner


def configure():
    original = json.loads((Path(__file__).with_name("compose.isolated.json")).read_text(encoding="utf-8"))
    settings = json.loads(subprocess.check_output(runner.DOCKER + [
        "compose", "-f", "docker-compose.yml", "-f", "compose.performance.yml", "config", "--format", "json"
    ], cwd=runner.PROJECT))
    original["name"] = "performancevalidation"
    for key, service in original["services"].items():
        service["container_name"] = service["container_name"].replace("cmp200-", "perfvalidation-", 1)
        service["environment"] = settings["services"][key]["environment"]
        if key == "orchestrator":
            service["ports"][0]["published"] = "18081"
        if any(not mount.get("read_only") for mount in service.get("volumes", [])):
            raise RuntimeError("The isolated validation stack must use read-only source mounts")
    return original
