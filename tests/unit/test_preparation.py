import numpy as np
import pandas as pd
import pytest

from movie_rec.data.eda_readiness import cohort_audit
from movie_rec.data.negative_sampling import NegativeSampler
from movie_rec.data.preparation import (
    GENRE_LABELS,
    IndexMapping,
    build_bundles,
    build_train,
    prepare_partitions,
)


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


@pytest.fixture
def toy():
    train = events(
        [(10, 100, 4, 1), (10, 300, 2, 2), (40, 200, 3, 2), (70, 400, 5, 3), (70, 100, 1, 3)]
    )
    validation = events(
        [(10, 200, 5, 4), (10, 999, 5, 5), (40, 100, 4, 4), (70, 300, 3, 5), (99, 100, 5, 5)]
    )
    # Deliberate repeated pairs only in this candidate-filter boundary fixture.
    test = events(
        [
            (10, 400, 4, 6),
            (10, 200, 5, 7),
            (70, 300, 5, 6),
            (70, 200, 4, 7),
            (99, 300, 5, 7),
            (10, 888, 4, 7),
        ]
    )
    movies = pd.DataFrame(
        {
            "item_id": [100, 200, 300, 400, 888, 999],
            "title": ["A", "B", "C", "D", "E", "F"],
            "genres": ["Action|Drama", "Action", "Comedy", "Comedy", "Horror", "Drama"],
        }
    )
    return {"train": train, "validation": validation, "test": test}, movies


def test_sorted_index_mapping_and_unknowns(toy):
    frames, movies = toy
    train = build_train(frames["train"], movies, 4)
    np.testing.assert_array_equal(train.mapping.users.raw_ids, [10, 40, 70])
    np.testing.assert_array_equal(train.mapping.items.raw_ids, [100, 200, 300, 400])
    np.testing.assert_array_equal(train.mapping.items.encode([400, 99, 100, 999]), [3, -1, 0, -1])
    np.testing.assert_array_equal(train.mapping.items.decode([3, 0, 1]), [400, 100, 200])
    assert int(train.mapping.users.encode(40)) == 1
    with pytest.raises(IndexError):
        train.mapping.items.decode([-1])
    with pytest.raises(IndexError):
        train.mapping.items.decode([4])
    with pytest.raises(ValueError):
        IndexMapping(np.array([100, 100]))


def test_matrix_semantics_and_model_inputs(toy):
    frames, movies = toy
    train = build_train(frames["train"], movies, 4)
    assert train.explicit.shape == train.observed.shape == train.positive.shape == (3, 4)
    assert train.explicit.dtype == np.float32
    assert train.explicit.nnz == train.observed.nnz == 5
    assert train.positive.nnz == 2
    assert train.explicit[0, 0] == 4 and train.positive[0, 0] == 1
    assert train.explicit[0, 2] == 2 and train.observed[0, 2] == 1 and train.positive[0, 2] == 0
    assert train.explicit[1, 1] == 3 and train.positive[1, 1] == 0
    assert train.observed[0, 1] == 0  # Missing, distinguished from an explicit rating.
    np.testing.assert_array_equal(train.activity["item_positive_count"], [1, 0, 0, 1])
    np.testing.assert_array_equal(train.activity["user_positive_count"], [1, 0, 1])
    np.testing.assert_array_equal(train.activity["user_observed_count"], [2, 1, 2])
    np.testing.assert_array_equal(train.positive_pairs, [[0, 0], [2, 3]])
    np.testing.assert_array_equal(train.positive_basket(0), [0])
    assert train.positive_basket(1).size == 0
    np.testing.assert_array_equal(train.negative_pool(0), [1, 3])
    np.testing.assert_array_equal(train.graph_edges(), [[0, 2], [3, 6]])
    assert train.item_genres.shape == (4, 18)
    assert train.user_genre_profiles.shape == (3, 18)
    assert train.user_genre_profiles[0, GENRE_LABELS.index("Action")] == 1
    assert train.user_genre_profiles[0, GENRE_LABELS.index("Drama")] == 1
    assert not train.user_genre_profiles[1].any()
    with pytest.raises(IndexError):
        train.negative_pool(-1)


def test_validation_test_candidates_and_cold_start(toy):
    frames, movies = toy
    train, evaluation = build_bundles(frames, movies, 4, [1, 2])
    validation, test = evaluation["validation"], evaluation["test"]
    np.testing.assert_array_equal(validation.eligible_users, [0])
    np.testing.assert_array_equal(validation.candidate_indices(0), [1, 3])
    np.testing.assert_array_equal(validation.relevant_indices(0), [1])
    assert validation.statistics["eligible_users"] == 1
    assert validation.statistics["unknown_user_events"] == 1
    assert validation.statistics["unknown_item_events"] == 1
    assert len(validation.ratings) == len(frames["validation"])
    np.testing.assert_array_equal(
        validation.ratings.unknown_item, [False, True, False, False, False]
    )
    reasons = {
        row["reason"]: row["users"] for row in validation.statistics["exclusive_exclusion_funnel"]
    }
    assert reasons["cold_user_no_train_rating"] == reasons["observed_user_no_train_positive"] == 1
    assert reasons["no_partition_positive"] == 1
    np.testing.assert_array_equal(test.eligible_users, [0, 2])
    np.testing.assert_array_equal(test.candidate_indices(0), [3])
    np.testing.assert_array_equal(test.relevant_indices(0), [3])
    np.testing.assert_array_equal(
        test.candidate_indices(2), [1]
    )  # Low-rated val item is already seen.
    np.testing.assert_array_equal(test.relevant_indices(2), [1])
    assert test.relevant.multiply(test.prior_observed).nnz == 0
    np.testing.assert_array_equal(
        train.negative_pool(0), [1, 3]
    )  # Held-out positives do not alter BPR pool.
    assert train.observed[0, 1] == train.observed[0, 3] == 0


def test_preparation_cohort_statistics_without_extended_profiles(toy):
    frames, movies = toy
    _, evaluation = build_bundles(frames, movies, 4, [1, 2])
    prior = frames["train"]
    extended = {
        "profiles",
        "standardized_mean_difference_eligible_vs_other_train_positive",
        "train_positive_activity_bands",
    }
    for name in ("validation", "test"):
        full = cohort_audit(frames["train"], frames[name], prior, 4, [1, 2])
        reduced = cohort_audit(
            frames["train"], frames[name], prior, 4, [1, 2], include_profiles=False
        )
        assert extended <= full.keys()
        assert reduced == {key: value for key, value in full.items() if key not in extended}
        assert all(
            value == full[key]
            for key, value in evaluation[name].statistics.items()
            if key in full
        )
        prior = pd.concat([prior, frames[name]], ignore_index=True)


def test_exact_temporal_boundaries_completeness_and_sensitivity():
    ratings = events(
        [(1 + i % 2, 100 + i, 4, t) for i, t in enumerate([1, 1, 2, 3, 3, 3, 4, 5, 6, 6])]
    )
    primary = {"id": "primary", "fractions": [0.5, 0.2, 0.3], "cutoff_timestamps_utc": [3, 4]}
    parts, bounds = prepare_partitions(ratings, primary, primary)
    assert [len(p) for p in parts.values()] == [6, 1, 3]
    assert bounds[0]["tied_rows"] == 3
    assert parts["train"]["timestamp"].max() < parts["validation"]["timestamp"].min()
    assert parts["validation"]["timestamp"].max() < parts["test"]["timestamp"].min()
    assert len(pd.concat(parts.values()).drop_duplicates(["user_id", "item_id"])) == len(ratings)
    shuffled, _ = prepare_partitions(ratings.iloc[::-1], primary, primary)
    for name in parts:
        pd.testing.assert_frame_equal(parts[name], shuffled[name])
    sensitivity = {
        "id": "sensitivity",
        "split": "global_temporal_development",
        "train_fraction_of_development": [2, 3],
    }
    dev, _ = prepare_partitions(ratings, primary, sensitivity)
    assert set(dev) == {"train", "validation"}
    assert len(dev["train"]) + len(dev["validation"]) == 7
    assert dev["validation"]["timestamp"].max() == 4
    with pytest.raises(ValueError, match="disagree"):
        prepare_partitions(ratings, dict(primary, cutoff_timestamps_utc=[2, 4]), primary)
    with pytest.raises(ValueError, match="unique-pair"):
        prepare_partitions(pd.concat([ratings, ratings.iloc[:1]]), primary, primary)


def test_train_transformations_do_not_depend_on_test_only_values(toy):
    frames, movies = toy
    before, _ = build_bundles(frames, movies, 4, [1, 2])
    changed = {**frames, "test": events([(777, 555, 1, 6), (10, 777, 5, 7)])}
    altered_movies = movies.copy()
    altered_movies.loc[altered_movies["item_id"] >= 888, "genres"] = "War"
    after, _ = build_bundles(changed, altered_movies, 4, [1, 2])
    np.testing.assert_array_equal(before.mapping.users.raw_ids, after.mapping.users.raw_ids)
    np.testing.assert_array_equal(before.mapping.items.raw_ids, after.mapping.items.raw_ids)
    for name in ("explicit", "observed", "positive"):
        assert (getattr(before, name) != getattr(after, name)).nnz == 0
    for name in before.activity:
        np.testing.assert_array_equal(before.activity[name], after.activity[name])
    np.testing.assert_array_equal(before.item_genres, after.item_genres)
    np.testing.assert_array_equal(before.user_genre_profiles, after.user_genre_profiles)
    np.testing.assert_array_equal(before.negative_pool(0), after.negative_pool(0))
    np.testing.assert_array_equal(before.popularity, after.popularity)
    np.testing.assert_array_equal(
        NegativeSampler(before, 42).sample_for_pair(0, 0, 15),
        NegativeSampler(after, 42).sample_for_pair(0, 0, 15),
    )
