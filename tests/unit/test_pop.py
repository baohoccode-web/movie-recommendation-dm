import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ContractError, Recommender, UnknownEntityError
from movie_rec.data.preparation import build_bundles
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.pop import MostPopular


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


@pytest.fixture
def bundles():
    frames = {
        "train": events(
            [
                (10, 100, 4, 1),
                (10, 200, 2, 2),
                (20, 100, 5, 2),
                (20, 300, 4, 3),
                (30, 400, 5, 3),
                (30, 500, 3, 3),
                (40, 200, 1, 3),
            ]
        ),
        "validation": events([(10, 500, 5, 4), (10, 900, 5, 4)]),
        "test": events([(20, 500, 5, 5), (30, 200, 5, 5)]),
    }
    movies = pd.DataFrame(
        {
            "item_id": [100, 200, 300, 400, 500, 900],
            "title": ["Toy"] * 6,
            "genres": ["Action"] * 6,
        }
    )
    metadata = BundleMetadata(
        "toy",
        "toy-protocol",
        "toy-processed",
        "ml1m-prepared-v1",
        "d03-v1",
        "sorted-raw-id-v1",
        "toy-source",
        "toy-train",
        "toy-users",
        "toy-items",
    )
    identity = {
        "dataset_id": metadata.dataset_id,
        "protocol_id": metadata.protocol_id,
        "processed_fingerprint": metadata.processed_fingerprint,
        "metadata": metadata,
    }
    train, partitions = build_bundles(frames, movies, 4, [5, 10, 20])
    return replace(train, **identity), replace(partitions["validation"], **identity)


def test_raw_candidate_scores_are_train_only(bundles):
    train, validation = bundles
    model: Recommender = MostPopular()
    model.fit(train)
    assert model.capabilities.supports_zero_positive_items
    assert validation.relevant_ids(10) == (500,)
    expected = {100: 2.0, 200: 0.0, 300: 1.0, 400: 1.0, 500: 0.0}
    assert model.score(10, train.catalog_ids) == expected
    assert model.score(20, train.catalog_ids) == expected
    assert model.score(40, train.catalog_ids) == expected  # Known user without positives.
    assert model.score(999, train.catalog_ids) == expected
    assert model.score(10, [np.int64(500), 100, 900, 0, 100]) == {500: 0.0, 100: 2.0}
    assert model.score(10, []) == {}
    assert model.score(10, [900, 0]) == {}
    # The fitted state is independent of later mutations of the input arrays.
    train.activity["item_positive_count"][:] = 0
    assert model.score(10, train.catalog_ids) == expected


def test_shared_ranking_filters_seen_and_breaks_ties(bundles):
    train, validation = bundles
    model = MostPopular()
    model.fit(train)
    assert recommend_with_fallback(train, validation, model, 10, 1).item_ids == (300,)
    for k in (5, 10, 20):
        result = recommend_with_fallback(train, validation, model, 10, k)
        assert result.item_ids == (300, 400, 500)
        assert result.supported_candidate_count == result.candidate_count == 3
        assert result.fallback_count == 0
        assert result.unsupported_candidate_count == 0
    with pytest.raises(UnknownEntityError):
        recommend_with_fallback(train, validation, model, 999, 5)


def test_unfitted_and_invalid_ids(bundles, tmp_path):
    model = MostPopular()
    with pytest.raises(ContractError, match="fitted"):
        model.score(10, [100])
    with pytest.raises(ContractError, match="fitted"):
        model.save(tmp_path / "pop")
    model.fit(bundles[0])
    for invalid in (True, np.bool_(True), 100.0, "100"):
        with pytest.raises(TypeError):
            model.score(10, [100, invalid])
        with pytest.raises(TypeError):
            model.score(invalid, [100])


def test_save_load_and_metadata_mismatch(bundles, tmp_path):
    train, _ = bundles
    model = MostPopular()
    model.fit(train)
    artifact = tmp_path / "pop"
    model.save(artifact)
    loaded = MostPopular.load(artifact, train)
    assert loaded.capabilities == model.capabilities
    assert loaded.score(30, train.catalog_ids) == model.score(10, train.catalog_ids)
    with pytest.raises(FileExistsError):
        model.save(artifact)
    for field in (
        "train_split_fingerprint",
        "user_mapping_fingerprint",
        "item_mapping_fingerprint",
        "schema_version",
        "mapping_version",
    ):
        different = replace(train, metadata=replace(train.metadata, **{field: "different"}))
        with pytest.raises(ContractError, match="mismatch"):
            MostPopular.load(artifact, different)


@pytest.mark.parametrize("invalid_count", [-1, 3, 2.0, True])
def test_reject_incompatible_state(bundles, tmp_path, invalid_count):
    train, _ = bundles
    model = MostPopular()
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "pop_counts.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["100"] = invalid_count
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ContractError, match="state"):
        MostPopular.load(tmp_path, train)


@pytest.mark.parametrize("state_text", [None, "{", "[]", '{"100":2}', '{"999":0}'])
def test_reject_missing_or_malformed_state(bundles, tmp_path, state_text):
    train, _ = bundles
    model = MostPopular()
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "pop_counts.json"
    if state_text is None:
        path.unlink()
    else:
        path.write_text(state_text, encoding="utf-8")
    with pytest.raises(ContractError, match="state"):
        MostPopular.load(tmp_path, train)


@pytest.mark.parametrize("field", ["model_id", "model_version", "contract_version"])
def test_reject_wrong_model_metadata(bundles, tmp_path, field):
    train, _ = bundles
    model = MostPopular()
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "model_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata[field] = "different"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ContractError, match="mismatch"):
        MostPopular.load(tmp_path, train)


@pytest.mark.parametrize("metadata_text", [None, "{", "{}"])
def test_reject_missing_or_malformed_metadata(bundles, tmp_path, metadata_text):
    train, _ = bundles
    model = MostPopular()
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "model_metadata.json"
    if metadata_text is None:
        path.unlink()
    else:
        path.write_text(metadata_text, encoding="utf-8")
    with pytest.raises(ContractError, match="metadata"):
        MostPopular.load(tmp_path, train)
