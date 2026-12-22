import json
from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ContractError, Recommender
from movie_rec.data.preparation import GENRE_LABELS, build_bundles
from movie_rec.evaluation.ranking import rank_candidates
from movie_rec.evaluation.recommendation import recommend_with_fallback, summarize_fallback
from movie_rec.models.content import ContentBased


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


def make_bundles(train_rows, genres, validation_rows):
    movies = pd.DataFrame({"item_id": list(genres), "title": "Toy", "genres": list(genres.values())})
    frames = {"train": events(train_rows), "validation": events(validation_rows)}
    train, partitions = build_bundles(frames, movies, 4, [5, 10, 20])
    metadata = BundleMetadata(
        "toy", "toy-protocol", "toy-processed", "ml1m-prepared-v1", "d03-v1",
        "sorted-raw-id-v1", "toy-source", "toy-train", "toy-users", "toy-items",
    )
    identity = {
        "dataset_id": metadata.dataset_id,
        "protocol_id": metadata.protocol_id,
        "processed_fingerprint": metadata.processed_fingerprint,
        "metadata": metadata,
    }
    return replace(train, **identity), replace(partitions["validation"], **identity)


@pytest.fixture
def bundles():
    # Content-A hand-computed example, including low ratings and a zero-positive candidate.
    return make_bundles(
        [
            (10, 10, 5, 1), (10, 20, 4, 1), (10, 30, 2, 1),
            (20, 101, 4, 1), (20, 102, 5, 1), (20, 309, 4, 1),
            (20, 400, 5, 1), (20, 401, 4, 1),
            (30, 101, 5, 1), (30, 205, 2, 1), (40, 30, 1, 1),
        ],
        {
            10: "Action", 20: "Action|Drama", 30: "Comedy",
            101: "Action|Drama", 102: "Action|Drama", 205: "Action",
            309: "Drama", 400: "Comedy", 401: "Comedy",
        },
        [(10, 205, 5, 2), (40, 101, 5, 2)],
    )


def test_hand_computed_cosine_and_candidate_alignment(bundles):
    train, validation = bundles
    profiles = train.user_genre_profiles.copy()
    genres = train.item_genres.copy()
    expected_profile = np.zeros(len(GENRE_LABELS), dtype=np.float32)
    expected_profile[GENRE_LABELS.index("Action")] = 1
    expected_profile[GENRE_LABELS.index("Drama")] = 0.5
    np.testing.assert_array_equal(profiles[int(train.mapping.users.encode(10))], expected_profile)

    model: Recommender = ContentBased(features=["genres"])
    model.fit(train)
    assert model.capabilities.supports_zero_positive_items
    assert train.popularity[train.mapping.items.encode(205)] == 0
    expected = {
        101: 3 / sqrt(10), 102: 3 / sqrt(10), 205: 2 / sqrt(5),
        309: 1 / sqrt(5), 400: 0.0, 401: 0.0,
    }
    scores = model.score(np.int64(10), [401, 999, 309, 205, 400, 102, 101, 205])
    assert scores == pytest.approx(expected, abs=1e-7)
    assert all(
        isinstance(score, float) and np.isfinite(score) and 0 <= score <= 1
        for score in scores.values()
    )
    assert scores[400] == scores[401] == 0.0
    assert model.score(30, [102]) == pytest.approx({102: 1.0}, abs=1e-7)
    assert model.score(10, [401, 400]) == {401: 0.0, 400: 0.0}
    assert rank_candidates(scores, [401, 400], (), 2) == [400, 401]

    result = recommend_with_fallback(train, validation, model, 10, 20)
    assert result.model_items == (101, 102, 205, 309, 400, 401)
    assert result.supported_candidate_count == result.candidate_count == 6
    assert result.fallback_count == 0
    reversed_scores = model.score(10, tuple(reversed(result.item_ids)))
    assert rank_candidates(reversed_scores, result.item_ids, (), 20) == list(result.item_ids)

    # Fit must keep its own normalized copies and leave D04 arrays intact.
    np.testing.assert_array_equal(train.item_genres, genres)
    np.testing.assert_array_equal(train.user_genre_profiles, profiles)
    train.item_genres[:] = 0
    train.user_genre_profiles[:] = 0
    assert model.score(10, validation.candidate_ids(10)) == pytest.approx(expected, abs=1e-7)


def test_empty_profiles_and_unknown_ids(bundles):
    train, validation = bundles
    model = ContentBased()
    model.fit(train)
    assert model.score(40, train.catalog_ids) == {}
    assert model.score(999, train.catalog_ids) == {}
    assert model.score(10, []) == {}
    assert model.score(10, [999]) == {}
    with pytest.raises(ContractError, match="cohort"):
        recommend_with_fallback(train, validation, model, 40, 5)


@pytest.mark.parametrize("empty_profile", [False, True])
def test_shared_fallback_for_undefined_cosine(empty_profile):
    train, validation = make_bundles(
        [
            (10, 10, 5, 1), (20, 101, 2, 1), (20, 102, 4, 1), (20, 205, 5, 1),
            (30, 102, 4, 1), (30, 205, 4, 1),
        ],
        {10: "Action", 101: "Comedy", 102: "Drama", 205: "Drama"},
        [(10, 101, 5, 2)],
    )
    # Simulate missing genre metadata consistently in both D04 feature arrays.
    train.item_genres[train.mapping.items.encode([102, 205])] = 0
    train.user_genre_profiles[train.mapping.users.encode([20, 30])] = 0
    if empty_profile:
        train.item_genres[train.mapping.items.encode(10)] = 0
        train.user_genre_profiles[train.mapping.users.encode(10)] = 0

    model = ContentBased()
    model.fit(train)
    candidates = validation.candidate_ids(10)
    assert candidates == (101, 102, 205)
    assert train.popularity[train.mapping.items.encode(candidates)].tolist() == [0, 2, 2]
    result = recommend_with_fallback(train, validation, model, 10, 2)
    if empty_profile:
        assert model.score(10, candidates) == {}
        assert result.model_items == ()
        assert result.fallback_items == (102, 205)
    else:
        # 101 has zero similarity and must precede the more popular unsupported items.
        assert model.score(10, candidates) == {101: 0.0}
        assert result.model_items == (101,)
        assert result.fallback_items == (102,)
    assert result.unsupported_candidate_count == (3 if empty_profile else 2)
    assert result.fallback_count == (2 if empty_profile else 1)
    diagnostics = summarize_fallback([result], validation)
    assert diagnostics["candidate_score_coverage"] == (0 if empty_profile else 1 / 3)
    assert diagnostics["catalog_coverage_before_fallback"] == (0 if empty_profile else 1 / 4)
    assert diagnostics["catalog_coverage_after_fallback"] == 2 / 4


def test_configuration_and_normal_usage_errors(bundles, tmp_path):
    config = json.loads(Path("configs/models/content.json").read_text(encoding="utf-8"))
    model = ContentBased(**config["params"])
    assert config["id"] == model.model_id == "content"
    assert model.model_version == "1"
    for invalid in ([], ["title"], ["genres", "title"], "genres", None):
        with pytest.raises(ValueError, match="features"):
            ContentBased(features=invalid)
    with pytest.raises(ContractError, match="fitted"):
        model.score(10, [101])
    with pytest.raises(ContractError, match="fitted"):
        model.save(tmp_path / "content")

    model.fit(bundles[0])
    for invalid in (True, np.bool_(True), 101.0, "101"):
        with pytest.raises(TypeError):
            model.score(10, [101, invalid])
        with pytest.raises(TypeError):
            model.score(invalid, [101])


def test_invalid_feature_inputs(bundles):
    train, _ = bundles
    model = ContentBased()
    with pytest.raises(ContractError, match="item_genres"):
        model.fit(replace(train, item_genres=train.item_genres[:, :-1]))
    train.user_genre_profiles[0, 0] = np.nan
    with pytest.raises(ContractError, match="user_genre_profiles"):
        model.fit(train)


def test_checkpoint_roundtrip_and_bundle_compatibility(bundles, tmp_path):
    train, validation = bundles
    train.item_genres[train.mapping.items.encode(205)] = 0
    model = ContentBased(features=["genres"])
    model.fit(train)
    artifact = tmp_path / "content"
    artifact.mkdir()  # E01 creates an empty directory before saving.
    model.save(artifact)
    with np.load(artifact / "content_state.npz", allow_pickle=False) as state:
        assert state["features"].tolist() == ["genres"]
    metadata = json.loads((artifact / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_id"] == "content"
    assert metadata["model_version"] == "1"
    assert metadata["data"]["processed_fingerprint"] == train.processed_fingerprint

    loaded = ContentBased.load(artifact, train)
    assert loaded.capabilities == model.capabilities
    for user in train.mapping.users.raw_ids:
        assert loaded.score(user, train.catalog_ids) == model.score(user, train.catalog_ids)
    assert recommend_with_fallback(train, validation, loaded, 10, 20) == (
        recommend_with_fallback(train, validation, model, 10, 20)
    )
    with pytest.raises(FileExistsError):
        model.save(artifact)

    for field in ("dataset_id", "user_mapping_fingerprint", "item_mapping_fingerprint"):
        other_metadata = replace(train.metadata, **{field: "different"})
        other_train = replace(train, metadata=other_metadata, dataset_id=other_metadata.dataset_id)
        with pytest.raises(ContractError, match="mismatch"):
            ContentBased.load(artifact, other_train)
