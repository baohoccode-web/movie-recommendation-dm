"""Resource guards and train-only scaling oracle."""

import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("benchmark_fpgrowth_train")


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


def test_timeout_stops_child(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "stop_reason", lambda *args: "timeout")
    with pytest.raises(RuntimeError, match="timeout"):
        bench.guarded([sys.executable, "-c", "import time; time.sleep(20)"], tmp_path)


@pytest.mark.parametrize("mismatch", [True, False])
def test_audit_protocol_and_evidence(bench, tmp_path, monkeypatch, mismatch):
    import json

    from movie_rec.data.prepared_io import TRAIN_FILES

    data = tmp_path / "input"
    (data / "train").mkdir(parents=True)
    for file in TRAIN_FILES | {"manifest.json"}:
        (data / file).touch()
    (data / "evaluation").mkdir()
    output = tmp_path / "report.json"

    def fake_worker(command, root):
        bench.check_files(Path(command[2]))
        mode = command[command.index("--worker") + 1]
        s = int(command[command.index("--support") + 1])
        length = int(command[command.index("--length") + 1])
        checkpoint = Path(command[-1])
        if mode == "preflight":
            return {"counts": {f"{k}-{l}": {"rules": 1} for k, l in bench.GRID}}
        if mode == "fit":
            checkpoint.mkdir()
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
    if mismatch:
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


def test_tree_rss_includes_real_interpreter(bench, tmp_path):
    record = bench.guarded(
        [
            sys.executable,
            "-c",
            "import time; x=bytearray(24*1024**2); time.sleep(.25); print('{}')",
        ],
        tmp_path,
    )
    assert record["worker_peak"] >= 24 * 1024**2
