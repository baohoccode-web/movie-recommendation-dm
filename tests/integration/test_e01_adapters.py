"""Exercise the integrated E01 runner with on-disk synthetic D03 bundles."""

import json
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movie_rec.data.preparation import build_bundles
from movie_rec.data.prepared_io import (
    load_evaluation_bundle,
    load_train_bundle,
    write_prepared,
)
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.experiments import runner


@pytest.fixture
def prepared(tmp_path):
    primary, protocol, _ = runner.read_protocol(Path("."), "warm_topk_v1")
    train_end, validation_end = protocol["cutoff_timestamps_utc"]

    def events(rows):
        return pd.DataFrame(
            rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64"
        )

    frames = {
        "train": events([
            (10, 100, 5, train_end - 2), (10, 200, 2, train_end - 1),
            (20, 100, 4, train_end - 1), (20, 300, 5, train_end),
            (30, 400, 2, train_end),
        ]),
        "validation": events([(10, 300, 5, validation_end)]),
        "test": events([(10, 400, 5, validation_end + 1)]),
    }
    movies = pd.DataFrame({
        "item_id": [100, 200, 300, 400], "title": "Toy", "genres": "Action",
    })
    train, partitions = build_bundles(frames, movies, 4, protocol["k"])
    path = tmp_path / "prepared"
    write_prepared(
        path, train, partitions, train.movies, np.array([10, 20, 30], dtype=np.int64),
        {
            "dataset_id": "ml1m",
            "protocol_id": protocol["id"],
            "source_fingerprint": "synthetic",
            "full_dataset_records": 7,
            "resolved_protocol": protocol,
            "cutoff_timestamps_utc": protocol["cutoff_timestamps_utc"],
            "config_hash": runner.canonical_hash({
                "primary": primary,
                "resolved": protocol,
                "dataset": runner.read(Path("configs/datasets/ml1m.json")),
            }),
        },
    )
    return path


@pytest.mark.parametrize(("model_id", "version", "validation_fallback"), [
    ("pop", "1", 0), ("itemcf", "2", 1), ("content", "1", 0), ("usercf", "1", 1),
    ("fpgrowth", "2", 1), ("bpr", "1", 1), ("lightgcn", "1", 1),
])
def test_integrated_runner(prepared, tmp_path, model_id, version, validation_fallback):
    root = tmp_path / "runs"
    benchmark = runner.read(Path("configs/experiments/ml1m_benchmark.json"))
    assert benchmark["models"] == [
        "pop", "itemcf", "content", "fpgrowth", "ease", "bpr", "lightgcn", "usercf",
    ]
    assert benchmark["novelty_alpha"] == 1
    assert set(runner.MODELS) == {
        "pop", "itemcf", "content", "fpgrowth", "usercf", "bpr", "lightgcn",
    }
    adapter, registered_version = runner.MODELS[model_id]
    assert registered_version == version

    directory = runner.run(prepared, model_id, root=root)
    config = runner.read(directory / "config.json")
    assert config["version"] == version
    train = load_train_bundle(prepared)
    validation = load_evaluation_bundle(prepared, "validation")
    assert validation.eligible_user_ids == (10,)
    assert validation.candidate_ids(10) == (300, 400)
    fitted = adapter(**config["model"]["params"])
    fitted.fit(train)
    restored = adapter.load(directory / "checkpoint", train)
    assert restored.score(10, (300, 400)) == fitted.score(10, (300, 400))
    if model_id == "content":
        assert config["model"]["params"] == {"features": ["genres"]}
        assert train.popularity[train.mapping.items.encode(400)] == 0
        assert restored.score(10, (300, 400)) == pytest.approx({300: 1.0, 400: 1.0})
    result = recommend_with_fallback(train, validation, restored, 10, 20)
    assert result.item_ids == (300, 400)
    assert result.fallback_count == validation_fallback

    report = runner.read(directory / "metrics.json")
    per_user = pd.read_parquet(directory / "per_user.parquet")
    assert list(per_user) == ["user_id", "k", "precision", "recall", "ndcg", "novelty"]
    if model_id == "fpgrowth":
        assert report["model_diagnostics"] == {
            "no_rule_user_count": 0, "users_evaluated": 1, "no_rule_rate": 0.0,
        }
    else:
        assert "model_diagnostics" not in report
    assert set(per_user.user_id) == {10}
    assert len(per_user) == 3
    for k in (5, 10, 20):
        row = report["by_k"][str(k)]
        assert row["macro"] == pytest.approx({
            "precision": 1 / k, "recall": 1, "ndcg": 1,
            "novelty": (log2(7 / 2) + log2(7)) / 2,
        })
        assert row["diagnostics"]["fallback_recommendation_count"] == validation_fallback
        assert row["diagnostics"]["candidate_count"] == 2

    # Only the synthetic test partition is opened here, via the frozen runner.
    runner.freeze(directory)
    test_run = runner.run(prepared, model_id, root=root, frozen=directory)
    test = load_evaluation_bundle(prepared, "test")
    assert test.candidate_ids(10) == (400,)
    assert recommend_with_fallback(train, test, restored, 10, 20).item_ids == (400,)
    manifest = runner.read(test_run / "manifest.json")
    assert manifest["timing"]["fit_seconds"] is None
    assert manifest["timing"]["checkpoint_load_seconds"] >= 0
    report = runner.read(test_run / "metrics.json")
    if model_id == "fpgrowth":
        # The only rule target (300) is now seen in validation.
        assert report["model_diagnostics"] == {
            "no_rule_user_count": 1, "users_evaluated": 1, "no_rule_rate": 1.0,
        }
    for k in (5, 10, 20):
        row = report["by_k"][str(k)]
        assert row["macro"] == pytest.approx({
            "precision": 1 / k, "recall": 1, "ndcg": 1, "novelty": log2(7),
        })
        assert row["diagnostics"]["candidate_count"] == 1
        assert row["diagnostics"]["fallback_recommendation_count"] == validation_fallback
    with pytest.raises(FileExistsError):
        runner.run(prepared, model_id, root=root, frozen=directory)


@pytest.mark.parametrize("change", [
    None, {"no_rule_user_count": False}, {"no_rule_user_count": -1, "no_rule_rate": -1},
    {"no_rule_user_count": 2, "no_rule_rate": 2}, {"users_evaluated": True},
    {"users_evaluated": 2}, {"no_rule_rate": False}, {"no_rule_rate": 0.5},
])
def test_fp_rejects_invalid_diagnostics_even_with_updated_inventory(prepared, tmp_path, change):
    directory = runner.run(prepared, "fpgrowth", root=tmp_path / "runs")
    path = directory / "metrics.json"
    report = runner.read(path)
    if change is None:
        del report["model_diagnostics"]
    else:
        report["model_diagnostics"].update(change)
    path.write_text(json.dumps(report), encoding="utf-8")
    manifest = runner.read(directory / "manifest.json")
    manifest["files"] = runner.inventory(directory)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="NoRuleRate"):
        runner.freeze(directory)
    assert not (directory / "frozen.json").exists()


@pytest.mark.parametrize("name", ["fpgrowth.json", "rules.npz"])
def test_fp_requires_checkpoint_files(prepared, tmp_path, name):
    directory = runner.run(prepared, "fpgrowth", root=tmp_path / "runs")
    manifest = runner.read(directory / "manifest.json")
    del manifest["files"][f"checkpoint/{name}"]
    with pytest.raises(ValueError, match="Incomplete"):
        runner.verify_evidence(directory, manifest, runner.read(directory / "config.json"))


@pytest.mark.parametrize(("field", "wrong"), [
    ("version", "1"), ("params", {}), ("sha256", "0" * 64),
])
def test_fp_rejects_mismatched_sidecar(prepared, tmp_path, field, wrong):
    directory = runner.run(prepared, "fpgrowth", root=tmp_path / "runs")
    path = directory / "checkpoint/fpgrowth.json"
    checkpoint = runner.read(path)
    checkpoint[field] = wrong
    path.write_text(json.dumps(checkpoint), encoding="utf-8")
    manifest = runner.read(directory / "manifest.json")
    manifest["files"] = runner.inventory(directory)
    with pytest.raises(ValueError, match="FP-Growth checkpoint"):
        runner.verify_evidence(directory, manifest, runner.read(directory / "config.json"))
