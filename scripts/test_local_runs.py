"""Exercise retention in disposable folders without touching real measurements."""
import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from scripts import ddqn_benchmark, windows_launcher
from scripts.local_runs import CACHE, CHARTS, PAPER, PILOT, cleanup, exclusive, new_run


def write(folder, relative, value="fixture"):
    path = folder / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
    return path


def result(folder, kind=PAPER, value="run"):
    path = folder / "ddqn200" if kind == PAPER else folder
    write(path, "integrity_validation.json", json.dumps({"status": "PASS", "run_count": 200}))
    write(path, "run_metrics_long.csv", value)
    for file in ("task_events.csv", "experiment_metadata.json", "recovery_events.csv",
                 "checkpoints/completed_runs.jsonl"):
        if not (path / file).exists():
            write(path, file)
    if kind == PILOT:
        write(path, "comparison/six_graphs.spv")
    else:
        write(folder, "policy/ddqn.pt")
        for name in ("paired.csv", "paired.sps", "seed_response.csv", *(c + ".png" for c in CHARTS)):
            write(path, "comparison/" + name)


@pytest.mark.parametrize("kind", [PAPER, PILOT])
def test_new_run_overwrites_only_its_own_outputs(tmp_path, kind):
    old = tmp_path / "local_runs" / kind
    result(old, kind, "old")
    other = tmp_path / "local_runs" / (PILOT if kind == PAPER else PAPER)
    saved = write(other, "keep.txt")
    stale = write(old, "ddqn_train/task_events.csv" if kind == PAPER else "variable_dictionary.csv")
    with new_run(tmp_path, kind) as stage:
        result(stage, kind, "new")
        assert stale.exists()
    assert not stale.exists() and saved.exists()
    assert next(old.rglob("run_metrics_long.csv")).read_text() == "new"
    assert not (tmp_path / CACHE / kind).exists()


def test_legacy_cleanup_preserves_custom_files_and_links(tmp_path):
    with exclusive(tmp_path) as (_, root):
        old = root / "ddqn_20261216_154321"
        last = root / "preganplus_vs_ddqn_20261217_154321"
        custom = root / "preganplus_vs_ddqn_20261218_154321"
        incomplete = root / "preganplus_vs_ddqn_20261219_154321"
        for folder in (old, last, custom, incomplete):
            result(folder, value=folder.name)
        write(custom, "notes.txt")
        (incomplete / "ddqn200/comparison/6_recovery.png").unlink()
        write(root, "matplotlib-cache/fontlist-v390.json")
        outside = tmp_path / "other"
        result(outside)
        (root / "ddqn_20261215_154321").symlink_to(outside, target_is_directory=True)
        cleanup(root, PAPER)
        cleanup(root, PAPER)
        assert not old.exists() and not last.exists() and not incomplete.exists()
        assert (custom / "notes.txt").is_file()
        assert (root / PAPER / "ddqn200/run_metrics_long.csv").read_text() == last.name
        assert not (root / "matplotlib-cache").exists()
        assert (outside / "policy/ddqn.pt").exists()


def test_failure_or_partial_output_never_replaces_previous(tmp_path):
    current = tmp_path / "local_runs" / PAPER
    result(current, value="previous")
    with pytest.raises(RuntimeError, match="export failed"):
        with new_run(tmp_path, PAPER) as stage:
            result(stage)
            raise RuntimeError("export failed")
    with pytest.raises(RuntimeError, match="Incomplete"):
        with new_run(tmp_path, PAPER) as stage:
            result(stage)
            (stage / "ddqn200/comparison/paired.sps").unlink()
    assert (current / "ddqn200/run_metrics_long.csv").read_text() == "previous"
    assert not stage.exists()


def test_restore_after_rename_failure(tmp_path, monkeypatch):
    current = tmp_path / "local_runs" / PAPER
    result(current, value="old")
    original = Path.rename

    def fail_publish(path, dest):
        if path == tmp_path / CACHE / PAPER:
            raise PermissionError("in use")
        return original(path, dest)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(PermissionError):
        with new_run(tmp_path, PAPER) as stage:
            result(stage, value="new")
    assert (current / "ddqn200/run_metrics_long.csv").read_text() == "old"


def test_interrupted_promotion_and_parallel_launch(tmp_path):
    backup = tmp_path / CACHE / ("previous_" + PAPER)
    result(backup)
    with new_run(tmp_path, PAPER) as stage:
        assert (tmp_path / "local_runs" / PAPER / "policy/ddqn.pt").exists()
        with pytest.raises(RuntimeError, match="Another"):
            with new_run(tmp_path, PILOT):
                pytest.fail("concurrent run entered")
        result(stage)


def test_reuse_current_checkpoint(tmp_path, monkeypatch):
    current = tmp_path / "local_runs" / PAPER
    result(current)
    previous = write(current, "policy/ddqn.pt", "previous trained model")
    digest = hashlib.sha256(previous.read_bytes()).hexdigest()
    monkeypatch.setattr(ddqn_benchmark, "ROOT", tmp_path)
    monkeypatch.setattr(ddqn_benchmark, "start", lambda **kwargs: None)
    monkeypatch.setattr(ddqn_benchmark, "urlopen", lambda *a, **kw: io.StringIO(json.dumps({"policy_sha256": digest})))
    for key in ("EDGE_DDQN_FOLDER", "EDGE_DDQN_POLICY", "EDGE_PREGANPLUS"):
        monkeypatch.setenv(key, "")

    def simulate(mode, output_dir, **kwargs):
        assert mode == "ddqn200"
        folder = Path(output_dir)
        assert (Path(os.environ["EDGE_DDQN_FOLDER"]) / "ddqn.pt").read_bytes() == previous.read_bytes()
        write(folder, "experiment_metadata.json", json.dumps({"policy_sha256": digest, "preganplus_transfer": {}}))
        return {"status": "PASS"}

    def simulate_export(folder):
        policy = (folder.parent / "policy/ddqn.pt").read_text()
        result(folder.parent, value="new")
        write(folder.parent, "policy/ddqn.pt", policy)

    monkeypatch.setattr(ddqn_benchmark, "run_experiment", simulate)
    monkeypatch.setattr(ddqn_benchmark, "export", simulate_export)
    with new_run(tmp_path, PAPER) as stage:
        ddqn_benchmark.compare(stage, previous)
    assert previous.read_text() == "previous trained model"
    assert (current / "ddqn200/run_metrics_long.csv").read_text() == "new"


def test_pilot_launcher_returns_stable_path(tmp_path, monkeypatch):
    monkeypatch.setattr(windows_launcher, "ROOT", tmp_path)
    monkeypatch.setattr(windows_launcher, "start", lambda **kwargs: None)
    monkeypatch.setattr(windows_launcher, "run", lambda *args: None)
    monkeypatch.setattr(windows_launcher, "export", lambda folder: result(folder, PILOT))
    for _ in range(2):
        assert windows_launcher.benchmark() == tmp_path / "local_runs" / PILOT
    assert [f.name for f in (tmp_path / "local_runs").iterdir()] == [PILOT]


def test_old_ddqn_only_keeps_last_checkpoint_until_paper_run(tmp_path):
    root = tmp_path / "local_runs"
    first = root / "ddqn_20261201_143000"
    last = root / "ddqn_20261203_111000"
    result(first)
    result(last)
    cleanup(root, PAPER)
    assert last.exists() and not first.exists()
    assert not (root / PAPER).exists()
    with new_run(tmp_path, PAPER) as stage:
        result(stage)
    assert not last.exists()
    assert (root / PAPER / "policy/ddqn.pt").is_file()
