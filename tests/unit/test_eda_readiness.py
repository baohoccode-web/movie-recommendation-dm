import pandas as pd
import pytest

from movie_rec.data.eda import development_summary, genre_metadata, gini
from movie_rec.data.eda_math_audit import lorenz_gini
from movie_rec.data.eda_readiness import cohort_audit, cutoff_sensitivity
from movie_rec.data.eda_temporal import global_temporal_split, partition_feasibility


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


def test_independent_cohort_exclusion_reasons_are_exhaustive():
    train = events(
        [(1, 10, 5, 1), (2, 11, 2, 2), (3, 12, 5, 3), (4, 13, 4, 4), (5, 14, 5, 5), (6, 15, 4, 6)]
    )
    later = events(
        [
            (1, 11, 5, 7),
            (2, 10, 5, 8),
            (3, 10, 2, 9),
            (4, 99, 5, 10),
            (5, 14, 5, 11),
            (7, 10, 5, 12),
        ]
    )
    report = cohort_audit(train, later, train, 4, [1, 5, 10])
    assert {row["reason"]: row["users"] for row in report["exclusive_exclusion_funnel"]} == {
        "no_partition_events": 1,
        "cold_user_no_train_rating": 1,
        "observed_user_no_train_positive": 1,
        "no_partition_positive": 1,
        "positive_items_all_cold": 1,
        "in_catalog_positives_all_previously_seen": 1,
        "eligible": 1,
    }
    assert report["eligible_users"] == 1
    assert report["positive_pair_funnel"] == {
        "all_partition_positive_pairs": 5,
        "with_train_positive_history": 3,
        "also_in_train_catalog": 2,
        "previously_seen_excluded": 1,
        "relevant_pairs": 1,
    }
    assert report["candidates_per_eligible_user"]["median"] == 5
    original = partition_feasibility(train, later, train, 4, [1, 5, 10])
    assert report["eligible_users"] == original["warm_eligible_users"]
    assert report["eligible_relevant_pairs"] == original["warm_relevant_pairs"]


def test_future_ids_labels_and_metadata_do_not_change_development_evidence():
    ratings = events(
        [
            (1, 1, 5, 1),
            (2, 2, 4, 2),
            (1, 3, 2, 3),
            (2, 1, 5, 4),
            (1, 2, 4, 5),
            (2, 3, 4, 6),
            (3, 4, 1, 7),
            (3, 5, 2, 8),
        ]
    )
    altered = ratings.copy()
    altered.loc[altered["timestamp"] > 6, ["user_id", "item_id", "rating"]] = [
        [99, 99, 5],
        [98, 98, 5],
    ]
    movies = pd.DataFrame(
        {"item_id": [1, 2, 3, 4, 5], "title": ["A (1970)"] * 5, "genres": ["Action"] * 5}
    )
    altered_movies = movies.copy()
    altered_movies.loc[altered_movies["item_id"] > 3, "genres"] = "Drama"
    earlier, validation, _, _ = global_temporal_split(ratings, [0.5, 0.25, 0.25])
    later_train, later_val, _, _ = global_temporal_split(altered, [0.5, 0.25, 0.25])
    pd.testing.assert_frame_equal(earlier, later_train)
    assert development_summary(earlier, 4) == development_summary(later_train, 4)
    assert genre_metadata(
        earlier, movies[movies["item_id"].isin(earlier["item_id"])]
    ) == genre_metadata(
        later_train, altered_movies[altered_movies["item_id"].isin(later_train["item_id"])]
    )
    assert cutoff_sensitivity(pd.concat([earlier, validation]), 4, [1]) == cutoff_sensitivity(
        pd.concat([later_train, later_val]), 4, [1]
    )


@pytest.mark.parametrize("counts", [[0, 1, 3], [2, 2, 2], [0, 0], [], [0, 1, 1, 10]])
def test_independent_lorenz_gini_agrees(counts):
    if counts and sum(counts):
        assert lorenz_gini(counts) == pytest.approx(gini(counts))
    else:
        assert lorenz_gini(counts) is None
