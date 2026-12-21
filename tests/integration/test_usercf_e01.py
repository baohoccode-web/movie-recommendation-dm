"""Clean-checkout synthetic D04 adapter contract for planned E01 registration.

Actual E01 runner and evaluator replay is explicitly run via e01_pinned_replay.py.
"""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from movie_rec.contracts import BundleMetadata, ModelArtifactMetadata
from movie_rec.data.preparation import build_bundles
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.usercf import UserCF


def test_usercf_planned_e01_contract(tmp_path):
    benchmark = json.loads(Path("configs/experiments/ml1m_benchmark.json").read_text())
    config = json.loads(Path("configs/models/usercf.json").read_text())
    assert benchmark["models"] == [
        "pop", "itemcf", "content", "fpgrowth", "ease", "bpr", "lightgcn", "usercf",
    ]
    assert config["id"] == UserCF.model_id == "usercf"
    assert UserCF.model_version == "1"
    assert config["params"] == {
        "neighborhood_size": 50, "shrinkage": 10, "min_support": 1, "block_size": 256,
    }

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

    train, validation = bind(train), bind(parts["validation"])
    model = UserCF(**config["params"])
    model.fit(train)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    model.save(checkpoint)
    ModelArtifactMetadata.load_for_train(checkpoint / "model_metadata.json", train,
                                         model_id="usercf", model_version="1")
    restored = UserCF.load(checkpoint, train)
    candidates = validation.candidate_ids(10)
    assert set(candidates) == {300, 400}
    assert restored.score(10, candidates) == model.score(10, candidates)
    result = recommend_with_fallback(train, validation, model, 10, 20)
    assert result.model_items == (300,) and result.fallback_items == (400,)
    assert recommend_with_fallback(train, validation, restored, 10, 20) == result
