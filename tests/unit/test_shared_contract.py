from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ContractError, ModelCapabilities, UnknownEntityError
from movie_rec.data.negative_sampling import NegativeSampler
from movie_rec.data.preparation import build_bundles, build_train
from movie_rec.evaluation.recommendation import (
    recommend_from_train,
    recommend_with_fallback,
    summarize_fallback,
)


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


@pytest.fixture
def bundles():
    frames = {
        "train": events(
            [
                (10, 100, 5, 1),
                (10, 300, 2, 2),
                (40, 200, 3, 2),
                (70, 400, 5, 3),
                (70, 100, 4, 3),
                (80, 500, 5, 3),
                (80, 600, 3, 3),
                (90, 700, 5, 3),
                (90, 400, 4, 3),
                (90, 100, 4, 3),
            ]
        ),
        "validation": events(
            [
                (10, 200, 5, 4),
                (10, 500, 2, 4),
                (10, 999, 5, 5),
                (40, 100, 4, 4),
                (70, 500, 5, 5),
                (99, 100, 5, 5),
            ]
        ),
        # Repeated low-rated validation pair deliberately tests all-prior filtering.
        "test": events([(10, 400, 4, 6), (10, 500, 5, 7), (70, 200, 5, 6), (99, 300, 4, 7)]),
    }
    movies = pd.DataFrame(
        {
            "item_id": [100, 200, 300, 400, 500, 600, 700, 999],
            "title": ["Toy"] * 8,
            "genres": ["Action"] * 8,
        }
    )
    train, partitions = build_bundles(frames, movies, 4, [1, 2])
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
    return (
        replace(train, **identity),
        replace(partitions["validation"], **identity),
        replace(partitions["test"], **identity),
    )


class DummyScorer:
    def __init__(self, scores, *, zero_positive=False):
        self.scores = scores
        self.capabilities = ModelCapabilities(zero_positive)
        self.calls = []

    def score(self, user_id, candidate_ids):
        self.calls.append((user_id, tuple(candidate_ids)))
        return self.scores


def test_raw_ids_and_zero_positive_contract(bundles):
    train, val, test = bundles
    assert train.catalog_ids == val.candidate_catalog_ids == (100, 200, 300, 400, 500, 600, 700)
    np.testing.assert_array_equal(train.popularity, [3, 0, 0, 2, 1, 0, 1])
    np.testing.assert_array_equal(
        train.mapping.items.decode(train.mapping.items.encode(train.catalog_ids)), train.catalog_ids
    )
    assert val.eligible_user_ids == (10, 70)
    assert val.candidate_ids(10) == (200, 400, 500, 600, 700)
    assert val.relevant_ids(10) == (200,)
    assert val.prior_observed_ids(10) == (100, 300)
    assert test.candidate_ids(10) == (400, 600, 700)
    assert test.relevant_ids(10) == (400,)
    assert test.prior_observed_ids(10) == (100, 200, 300, 500)
    assert not val.is_eligible(40) and not val.is_eligible(99)
    with pytest.raises(UnknownEntityError):
        val.candidate_ids(0)
    with pytest.raises(ContractError, match="cohort"):
        recommend_with_fallback(train, val, DummyScorer({}), 40, 2)
    assert train.mapping.items.encode(999) == -1
    for invalid in (100.5, "100", True):
        with pytest.raises(TypeError):
            train.mapping.items.encode(invalid)
        with pytest.raises(TypeError):
            train.mapping.items.decode(invalid)


def test_negative_sampler_reproducibility_and_all_observed_exclusion(bundles):
    train, _, _ = bundles
    a, b = NegativeSampler(train, 42), NegativeSampler(train, 42)
    for count in (1, 20):
        np.testing.assert_array_equal(
            a.sample_for_pair(0, 0, count), b.sample_for_pair(0, 0, count)
        )
    negatives = a.sample_for_pair(0, 0, 5, replace=False)
    assert negatives.dtype == np.int64
    assert set(train.mapping.items.decode(negatives)) == {200, 400, 500, 600, 700}
    assert a.sample_for_pair(0, 0, 0).size == 0
    with pytest.raises(ValueError, match="distinct"):
        a.sample_for_pair(0, 0, 6, replace=False)
    with pytest.raises(ValueError, match="nonnegative"):
        a.sample_for_pair(0, 0, -1)
    with pytest.raises(ContractError, match="train positive"):
        a.sample_for_pair(0, 2)
    with pytest.raises(ContractError, match="zero-positive"):
        a.sample_for_pair(1, 1)
    with pytest.raises(IndexError):
        a.sample_for_pair(10, 100)
    with pytest.raises(TypeError):
        a.sample_for_pair(True, 0)


def test_negative_sampler_empty_pool():
    train = build_train(
        events([(10, 100, 5, 1), (10, 200, 2, 2)]),
        pd.DataFrame({"item_id": [100, 200], "title": ["A", "B"], "genres": ["Action", "Drama"]}),
        4,
    )
    result = NegativeSampler(train, 42).sample_for_pair(0, 0, 8, replace=False)
    assert result.dtype == np.int64 and result.size == 0


def test_supported_first_fallback_and_audit(bundles):
    train, val, _ = bundles
    scorer = DummyScorer({700: 3, 500: 3})
    first = recommend_with_fallback(train, val, scorer, 10, 4)
    assert scorer.calls == [(10, (200, 400, 500, 600, 700))]
    assert first.model_items == (500, 700)
    assert first.fallback_items == (400, 200)
    assert first.unsupported_candidate_count == 3
    second = recommend_with_fallback(train, val, DummyScorer({500: -100}), 70, 4)
    assert second.item_ids == (500, 700, 200, 300)
    audit = summarize_fallback([first, second], val)
    assert (
        audit["k"] == 4 and audit["users_with_fallback"] == 2 and audit["user_fallback_rate"] == 1
    )
    assert audit["fallback_recommendation_count"] == 5
    assert audit["unsupported_candidate_count"] == 7
    assert audit["candidate_score_coverage"] == 3 / 10
    assert audit["catalog_coverage_before_fallback"] == 2 / 7
    assert audit["catalog_coverage_after_fallback"] == 5 / 7
    assert summarize_fallback([], val)["user_fallback_rate"] is None
    with pytest.raises(ContractError, match="mixes"):
        summarize_fallback([first, first], val)
    with pytest.raises(ContractError, match="mixes"):
        summarize_fallback([first, replace(second, k=3)], val)
    with pytest.raises(ContractError, match="mixes"):
        summarize_fallback([first], bundles[2])


def test_train_only_recommendation_reuses_ranking(bundles):
    train, val, _ = bundles
    scorer = DummyScorer({700: -3, 500: -3})
    result = recommend_from_train(train, scorer, 10, 20)
    assert scorer.calls == [(10, (200, 400, 500, 600, 700))]
    assert result.partition == "demo_train"
    assert result.model_items == (500, 700)
    assert result.fallback_items == (400, 200, 600)
    assert result.candidate_count == 5
    assert result.item_ids == recommend_with_fallback(train, val, scorer, 10, 20).item_ids
    # Warm train users can be selected even when they are outside validation eligibility.
    assert not val.is_eligible(80)
    assert recommend_from_train(train, DummyScorer({}), 80, 2).item_ids == (100, 400)
    with pytest.raises(UnknownEntityError):
        recommend_from_train(train, scorer, 999, 10)
    with pytest.raises(ContractError, match="positive train"):
        recommend_from_train(train, scorer, 40, 10)
    with pytest.raises(ContractError, match="noncandidate"):
        recommend_from_train(train, DummyScorer({300: 1}), 10, 10)
    with pytest.raises(ContractError, match="zero-positive"):
        recommend_from_train(train, DummyScorer({200: 1}), 10, 10)


def test_empty_scores_and_legitimate_zero_positive_scores(bundles):
    train, val, _ = bundles
    result = recommend_with_fallback(train, val, DummyScorer({}), 10, 20)
    assert result.item_ids == (400, 500, 700, 200, 600)
    assert result.fallback_count == 5
    result = recommend_with_fallback(
        train, val, DummyScorer({200: 1, 400: 0}, zero_positive=True), 10, 2
    )
    assert result.model_items == (200, 400) and not result.fallback_items


@pytest.mark.parametrize(
    "scores",
    [
        {400: float("nan")},
        {400: float("inf")},
        {400: -float("inf")},
        {400: "1"},
        {100: 1},
        {999: 1},
        {3: 1},
        {True: 1},
        {200: 1},
        [(400, 1)],
    ],
)
def test_invalid_scores_do_not_trigger_fallback(bundles, scores):
    train, val, _ = bundles
    with pytest.raises(ContractError):
        recommend_with_fallback(train, val, DummyScorer(scores), 10, 1)


def test_scoring_exception_and_incompatible_metadata(bundles):
    train, val, _ = bundles

    class BrokenScorer:
        def score(self, user_id, candidate_ids):
            raise RuntimeError("broken adapter")

    with pytest.raises(RuntimeError, match="broken adapter"):
        recommend_with_fallback(train, val, BrokenScorer(), 10, 2)
    with pytest.raises(ContractError, match="fingerprints"):
        recommend_with_fallback(
            train,
            replace(val, metadata=replace(val.metadata, item_mapping_fingerprint="other")),
            DummyScorer({}),
            10,
            2,
        )
