"""Resource guards and train-only scaling oracle."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("benchmark_fpgrowth_train")


@pytest.fixture
def worker_memory(bench, monkeypatch):
    # Small subprocess tests should be independent of host memory pressure.
    monkeypatch.setattr(bench.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * 1024**3))


def test_limits(bench):
    gb = 1024**3
    assert bench.budget(10 * gb) == 7 * gb
    assert bench.budget(4 * gb) == 2 * gb
    assert bench.budget(gb) == 0
    assert bench.stop_reason(900, 0, gb, 4 * gb) == "timeout"
    assert bench.stop_reason(1, gb, gb, 4 * gb) == "rss"
    assert bench.stop_reason(1, 1, gb, gb) == "reserve"
    assert bench.stop_reason(1, 1, gb, 4 * gb) is None


def test_train_only(bench, tmp_path):
    (tmp_path / "evaluation").mkdir()
    with pytest.raises(ValueError):
        bench.check_files(tmp_path)


def test_preflight(bench):
    # ABC, ABC, AB, C, empty. All directions exceed 30%.
    result = bench.patterns([7, 7, 11], 2, 3)
    assert result == {"singles": 3, "pairs": 3, "triples": 1, "rules": 9}
    assert bench.patterns([7, 7, 11], 3, 3) == {"singles": 3, "pairs": 1, "triples": 0, "rules": 2}
    assert bench.patterns([7, 7, 11], 2, 2)["rules"] == 6


def test_timeout_stops_child(bench, tmp_path, monkeypatch, worker_memory):
    monkeypatch.setattr(bench, "stop_reason", lambda *args: "timeout")
    with pytest.raises(RuntimeError, match="timeout") as error:
        bench.guarded([sys.executable, "-c", "import time; time.sleep(20)"], tmp_path)
    assert error.value.observation["elapsed_s"] >= 0
    assert "rss" in error.value.observation


@pytest.mark.parametrize("mismatch", [True, False, "timeout", "corrupt"])
def test_audit_protocol_and_evidence(bench, tmp_path, monkeypatch, mismatch):
    import json

    from movie_rec.data.prepared_io import TRAIN_FILES

    data = tmp_path / "input"
    (data / "train").mkdir(parents=True)
    for file in TRAIN_FILES | {"manifest.json"}:
        (data / file).touch()
    (data / "evaluation").mkdir()
    output = tmp_path / "report.json"

    directories = set()

    def fake_worker(command, root):
        directory = Path(command[command.index("--progress-dir") + 1])
        assert directory.parent == root and directory not in directories
        directories.add(directory)
        bench.check_files(Path(command[2]))
        mode = command[command.index("--worker") + 1]
        s = int(command[command.index("--support") + 1])
        length = int(command[command.index("--length") + 1])
        checkpoint = Path(command[-1])
        if mode == "preflight":
            return {"counts": {f"{k}-{l}": {"rules": 1} for k, l in bench.GRID}}
        if mode == "fit":
            checkpoint.mkdir()
            if mismatch in ("timeout", "corrupt"):
                bench.Progress(directory)("mining", pairs=100, triples=42)
                if mismatch == "corrupt":
                    (directory / "phase.json").write_text("{")
                raise RuntimeError("timeout")
        if mode == "load":
            assert checkpoint.is_dir()
        return {
            "params": [s, length],
            "signature": {
                "rules": 1,
                "input": "test",
                "rule_hash": "changed" if mismatch and mode == "load" else "stable",
            },
            "mode": mode,
            mode: {"wall_s": 1},
            "save": {"wall_s": 1},
        }

    monkeypatch.setattr(bench, "guarded", fake_worker)
    if mismatch == "corrupt":
        with pytest.raises(RuntimeError, match="timeout"):
            bench.audit(data, output)
        report = json.loads(output.read_text())
        assert "progress_error" in report and report["error"] == "timeout"
    elif mismatch == "timeout":
        with pytest.raises(RuntimeError, match="timeout"):
            bench.audit(data, output)
        report = json.loads(output.read_text())
        assert report["last_progress"]["phase"] == "mining"
        assert report["last_progress"]["triples"] == 42
        assert report["active"] == ["fit", 5, 2]
    elif mismatch:
        with pytest.raises(RuntimeError, match="mismatch"):
            bench.audit(data, output)
        assert json.loads(output.read_text())["active"] == ["load", 5, 2]
    else:
        bench.audit(data, output)
        result = json.loads(output.read_text())
        assert result["active"] is None
        assert result["pilot_seconds"]["fit"]["n"] == 5
        assert len(result["records"]) == 24
        with pytest.raises(FileExistsError):
            bench.audit(data, output)
    assert (data / "evaluation").is_dir()
    assert not list(tmp_path.glob("m03-*"))


def test_tree_rss_includes_real_interpreter(bench, tmp_path, worker_memory):
    record = bench.guarded(
        [
            sys.executable,
            "-c",
            "import time; x=bytearray(24*1024**2); time.sleep(.25); print('{}')",
        ],
        tmp_path,
    )
    assert record["worker_peak"] >= 24 * 1024**2


def test_progress_keeps_phase_and_counts(bench, tmp_path):
    import json

    directory = tmp_path / "worker"
    path = directory / "phase.json"
    update = bench.Progress(directory)
    update("root")
    update("mining", pairs=12, triples=6)
    info = json.loads(path.read_text())
    assert info["phase"] == "mining"
    assert info["pairs"] == 12 and info["triples"] == 6
    assert info["seconds"]["root"] >= 0
    assert info["rss"] > 0
    update("rules", accepted=9)
    assert json.loads(path.read_text())["triples"] == 6


def test_no_progress_clobber(bench, tmp_path):
    for name in ("phase.json", "phase.tmp"):
        (tmp_path / name).write_text("prior")
    update = bench.Progress(tmp_path)
    update("mining")
    assert "progress_error" in update.info
    for name in ("phase.json", "phase.tmp"):
        assert (tmp_path / name).read_text() == "prior"


def test_progress_io_does_not_interrupt_fit(bench, tmp_path, monkeypatch):
    update = bench.Progress(tmp_path / "worker")

    def fail(*args):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", fail)
    update("mining", pairs=15)
    update("complete", accepted=4)
    assert update.info["phase"] == "complete" and update.info["accepted"] == 4
    assert "locked" in update.info["progress_error"]


def test_worker_without_progress_dir_leaves_parent_untouched(bench, tmp_path, monkeypatch):
    from movie_rec.data import prepared_io

    directory = tmp_path / "data"
    directory.mkdir()
    for name in ("phase.json", "phase.tmp"):
        (tmp_path / name).write_text("prior")
    monkeypatch.setattr(bench, "check_files", lambda _: None)

    def stop(_):
        raise ValueError("test stop")

    monkeypatch.setattr(prepared_io, "load_train_bundle", stop)
    with pytest.raises(ValueError, match="test stop"):
        bench.worker(directory, "fit", 5, 2, tmp_path / "checkpoint")
    assert all((tmp_path / name).read_text() == "prior" for name in ("phase.json", "phase.tmp"))


def test_independent_rule_digest(bench):
    import hashlib
    import struct

    verify = importlib.import_module("verify_fpgrowth_benchmark")
    # ABC, ABC, AB, C, empty
    bits = [7, 7, 11]
    singles, triples = verify.oracle(bits, 2)
    expected = hashlib.sha256()
    for i in range(3):
        for j in range(3):
            if i != j:
                expected.update(struct.pack("<4q", i, j, 3 if 2 not in (i, j) else 2, 3))
    assert singles == (6, expected.hexdigest())
    for row in [(0, 1, 2, 2, 3), (0, 2, 1, 2, 2), (1, 2, 0, 2, 2)]:
        expected.update(struct.pack("<5q", *row))
    assert triples == (9, expected.hexdigest())
