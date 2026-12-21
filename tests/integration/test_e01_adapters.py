"""Exercise the integrated E01 runner with on-disk synthetic D03 bundles."""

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
])
def test_integrated_runner(prepared, tmp_path, model_id, version, validation_fallback):
    root = tmp_path / "runs"
    benchmark = runner.read(Path("configs/experiments/ml1m_benchmark.json"))
    assert benchmark["models"] == [
        "pop", "itemcf", "content", "fpgrowth", "ease", "bpr", "lightgcn", "usercf",
    ]
    assert benchmark["novelty_alpha"] == 1
    assert set(runner.MODELS) == {"pop", "itemcf", "content", "usercf"}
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
    for k in (5, 10, 20):
        row = report["by_k"][str(k)]
        assert row["macro"] == pytest.approx({
            "precision": 1 / k, "recall": 1, "ndcg": 1, "novelty": log2(7),
        })
        assert row["diagnostics"]["candidate_count"] == 1
        assert row["diagnostics"]["fallback_recommendation_count"] == validation_fallback
    with pytest.raises(FileExistsError):
        runner.run(prepared, model_id, root=root, frozen=directory)
