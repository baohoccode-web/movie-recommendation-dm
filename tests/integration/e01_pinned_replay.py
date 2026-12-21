"""Read-only compatibility audit against the reviewed, unmerged E01 source."""

import importlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ModelArtifactMetadata
from movie_rec.data.preparation import build_bundles
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.usercf import UserCF

E01_REVISION = "be13a3f1feb54a009cfebb0ee5601d5bb2209fe7"


@pytest.fixture
def e01(tmp_path, monkeypatch):
    """Import only E01's actual modules from a temporary, pinned Git snapshot."""
    available = subprocess.run(["git", "cat-file", "-e", f"{E01_REVISION}^{{commit}}"],
                               capture_output=True, check=False)
    if available.returncode:
        pytest.fail("Reviewed E01 commit is unavailable; fetch the documented E01 ref before replay.")
    modules = {
        "evaluation": ("metrics", "aggregation", "evaluator", "__main__"),
        "experiments": ("artifacts", "evidence", "runner"),
    }
    names = []
    for package, files in modules.items():
        directory = tmp_path / package
        directory.mkdir()
        for name in files:
            source = f"src/movie_rec/{package}/{name}.py"
            result = subprocess.run(["git", "show", f"{E01_REVISION}:{source}"],
                                    check=True, capture_output=True)
            (directory / f"{name}.py").write_bytes(result.stdout)
            names.append(f"movie_rec.{package}.{name}")
        installed_package = importlib.import_module(f"movie_rec.{package}")
        monkeypatch.setattr(installed_package, "__path__", [str(directory), *installed_package.__path__])
    try:
        yield (importlib.import_module("movie_rec.experiments.runner"),
               importlib.import_module("movie_rec.evaluation.evaluator"))
    finally:
        for name in names:
            sys.modules.pop(name, None)
            parent, child = name.rsplit(".", 1)
            package = sys.modules[parent]
            if hasattr(package, child):
                delattr(package, child)


def test_e01_usercf_registry_contract(e01, tmp_path, monkeypatch, capsys):
    runner, evaluator = e01

    def events(rows):
        return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"],
                            dtype="int64")

    frames = {
        "train": events([(10, 100, 5, 1), (10, 200, 2, 1), (20, 100, 4, 1),
                         (20, 300, 5, 1), (30, 400, 2, 1)]),
        "validation": events([(10, 300, 5, 2)]),
        "test": events([(10, 400, 5, 3)]),
    }
    movies = pd.DataFrame({"item_id": [100, 200, 300, 400], "title": "Toy", "genres": "Action"})
    train, parts = build_bundles(frames, movies, 4, [5, 10, 20])
    meta = BundleMetadata("ml1m", "warm_topk_v1", "toy-processed", "ml1m-prepared-v1",
                          "d03-v1", "sorted-raw-id-v1", "source", "split", "users", "items")

    def bind(bundle):
        return replace(bundle, metadata=meta, dataset_id=meta.dataset_id,
                       protocol_id=meta.protocol_id, processed_fingerprint=meta.processed_fingerprint)

    train, validation, test = bind(train), bind(parts["validation"]), bind(parts["test"])
    primary, protocol, _ = runner.read_protocol(Path("."), meta.protocol_id)
    manifest = {"dataset_id": meta.dataset_id, "protocol_id": meta.protocol_id,
                "processed_fingerprint": meta.processed_fingerprint, "positive_threshold": 4,
                "resolved_protocol": protocol, "cutoff_timestamps_utc": protocol["cutoff_timestamps_utc"],
                "config_hash": runner.canonical_hash({"primary": primary, "resolved": protocol,
                    "dataset": runner.read(Path("configs/datasets/ml1m.json"))})}
    assert "pop" in runner.MODELS
    with pytest.raises(ValueError, match="unimplemented"):
        runner.resolve(train, "usercf", manifest)
    monkeypatch.setitem(runner.MODELS, "usercf", (UserCF, UserCF.model_version))
    cli = importlib.import_module("movie_rec.evaluation.__main__")
    monkeypatch.setattr(sys, "argv", ["evaluation", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0 and "usercf" in capsys.readouterr().out
    # The eventual merge must retain E01's novelty_alpha and D014's eight model IDs.
    e01_config = json.loads(subprocess.check_output([
        "git", "show", f"{E01_REVISION}:configs/experiments/ml1m_benchmark.json",
    ]))
    original_read = runner.read
    benchmark_path = Path("configs/experiments/ml1m_benchmark.json")
    planned = original_read(benchmark_path)
    assert e01_config["models"] == planned["models"][:-1]
    assert planned["models"][-1] == "usercf"

    def merged_read(path):
        if path == benchmark_path:
            return {**e01_config, **planned}
        return original_read(path)

    monkeypatch.setattr(runner, "read", merged_read)
    config = runner.resolve(train, "usercf", manifest)
    assert config["model"]["id"] == "usercf" and config["version"] == "1"
    assert config["model"]["params"] == {"neighborhood_size": 50, "shrinkage": 10,
                                          "min_support": 1, "block_size": 256}
    assert config["seed"] is None and config["device"] == "cpu"
    adapter, version = runner.MODELS["usercf"]
    model = adapter(**config["model"]["params"])
    model.fit(train)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()  # E01 creates an empty destination first.
    model.save(checkpoint)
    metadata = ModelArtifactMetadata.load_for_train(checkpoint / "model_metadata.json", train,
                                                    model_id="usercf", model_version=version)
    restored = adapter.load(checkpoint, train)
    result = recommend_with_fallback(train, validation, model, 10, 20)
    assert result.model_items == (300,) and result.fallback_items == (400,)
    assert restored.score(10, validation.candidate_ids(10)) == model.score(
        10, validation.candidate_ids(10))
    assert recommend_with_fallback(train, validation, restored, 10, 20) == result
    # Exercise actual E01 evaluation, both D04 metadata discovery and runner-supplied metadata.
    expected = evaluator.evaluate(train, validation, model, ks=tuple(protocol["k"]))
    actual = evaluator._evaluate(train, validation, restored, checkpoint_metadata=metadata,
                                 ks=tuple(protocol["k"]))
    assert expected["by_k"] == actual["by_k"]
    assert actual["by_k"][10]["macro"]["recall"] == 1
    assert actual["by_k"][20]["diagnostics"]["fallback_recommendation_count"] == 1
    with pytest.raises(ValueError, match="locked"):
        evaluator.evaluate(train, test, restored)
    with pytest.raises(ValueError, match="verified"):
        evaluator._evaluate(train, test, restored, checkpoint_metadata=metadata)
