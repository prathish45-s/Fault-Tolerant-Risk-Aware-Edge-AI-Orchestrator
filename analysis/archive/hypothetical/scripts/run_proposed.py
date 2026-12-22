"""Load the Proposed experiment harness for an isolated Docker stack."""

import sys
import types
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
BASE = PROJECT_ROOT / "local_runs"
PROJECT = PROJECT_ROOT / "edge-ai-orchestrator"
DOCKER = ["docker", "--context", "desktop-linux"]
PREFIX = "cmp200-"


def load_harness():
    path = PROJECT / "experiments/experiment_framework.py"
    source = path.read_text(encoding="utf-8")
    source = source.replace('"edge-node-1-low"', f'"{PREFIX}edge-node-1-low"')
    source = source.replace('"edge-ai-orchestrator"', f'"{PREFIX}edge-ai-orchestrator"')
    module = types.ModuleType("isolated_experiment_framework")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), module.__dict__)
    module.CONTAINERS_BY_NODE = {
        node: name if name.startswith(PREFIX) else PREFIX + name
        for node, name in module.CONTAINERS_BY_NODE.items()
    }
    module.ALL_AGENT_CONTAINERS = tuple(module.CONTAINERS_BY_NODE.values())
    module.ALGORITHMS = ("PROPOSED_RISK_AWARE",)
    return module
