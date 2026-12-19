import json
import math

import pandas as pd
import pytest

from movie_rec.data.acquisition import AcquisitionError
from movie_rec.data.eda import (
    descriptive_summary,
    development_summary,
    gini,
    load_verified_data,
    overlap_sample,
    popularity_summary,
    sparsity_blocks,
)
from movie_rec.data.eda_temporal import (
    describe,
    feasibility_report,
    global_temporal_split,
    partition_feasibility,
    per_user_development_split,
)

COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def events(rows):
    return pd.DataFrame(rows, columns=COLUMNS, dtype="int64")


@pytest.fixture
def toy():
    ratings = events(
        [(1, 10, 5, 978300760), (1, 11, 3, 978300761), (2, 10, 4, 978300761), (2, 12, 2, 978300762)]
    )
    movies = pd.DataFrame(
        {
            "item_id": [10, 11, 12, 13],
            "title": ["A (2000)", "B (2000)", "C (1999)", "D (2000)"],
            "genres": ["Drama|Comedy", "Drama", "Action", "Comedy"],
        }
    )
    return ratings, movies, pd.Index([1, 2, 3], name="user_id")


def test_descriptive_counts_and_density(toy):
    summary = descriptive_summary(*toy)
    overview = summary["overview"]
    assert overview["unique_pairs"] == 4
    assert overview["rated_items"] == 3
    assert overview["catalog_matrix_shape"] == [3, 4]
    assert overview["catalog_density"] == pytest.approx(4 / 12)
    assert overview["rated_density"] == pytest.approx(4 / 6)
    assert overview["catalog_sparsity"] == pytest.approx(8 / 12)
    assert summary["ratings"]["distribution"]["mean"] == 3.5
    assert summary["ratings"]["distribution"]["median"] == 3.5
    assert summary["ratings"]["distribution"]["std"] == pytest.approx(math.sqrt(1.25))
    assert summary["ratings"]["counts"] == {"1": 0, "2": 1, "3": 1, "4": 1, "5": 1}
    profile = summary["thresholds"]
    assert [x["positive_pairs"] for x in profile] == [3, 2, 1]
    assert profile[0]["density"] == 0.25
    assert profile[1]["items_with_positives"] == 1
    assert profile[2]["user_coverage"] == pytest.approx(1 / 3)
    assert summary["users"]["mean_rating"]["mean"] == 3.5
    assert summary["users"]["rating_proportion_by_entity"]["5"]["mean"] == 0.25
    assert summary["temporal"]["events_in_timestamp_ties"] == 2
    assert summary["temporal"]["monthly"][0]["active_users"] == 2
    assert summary["metadata"]["catalog_genre_counts"]["Drama"] == 2
    labels = summary["metadata"]["genre_labels"]
    assert (
        summary["metadata"]["genre_cooccurrence_catalog"][labels.index("Drama")][
            labels.index("Comedy")
        ]
        == 1
    )
    assert summary["metadata"]["release_year_counts"] == {"1999": 1, "2000": 3}
    json.dumps(summary, allow_nan=False)


def test_gini_and_top_share():
    assert gini([0, 1, 3]) == pytest.approx(0.5)
    assert gini([2, 2, 2]) == pytest.approx(0)
    assert gini([0, 0]) is None
    assert gini([]) is None
    result = popularity_summary(pd.Series([0, 1, 3]))
    assert result["top_percent"]["1"] == {"items": 1, "interaction_share": 0.75}
    assert result["items_with_no_ratings"] == 1


def test_global_split_keeps_ties():
    ratings = events([(i, i, 4, t) for i, t in enumerate([1, 1, 2, 3, 3, 3, 4, 5, 6, 6])])
    train, val, test, cuts = global_temporal_split(ratings, [0.5, 0.2, 0.3])
    assert [len(train), len(val), len(test)] == [6, 1, 3]
    assert cuts[0]["overshoot_rows"] == 1
    assert cuts[0]["tied_rows"] == 3
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert set(train.index).isdisjoint(val.index)
    assert set(train.index).isdisjoint(test.index)
    assert sorted([*train.index, *val.index, *test.index]) == list(ratings.index)


def test_exact_decimal_split_ranks_do_not_round_up_an_extra_row():
    ratings = events([(1, item, 4, item) for item in range(1, 11)])
    train, val, test, cuts = global_temporal_split(ratings, [0.1, 0.2, 0.7])
    assert [len(train), len(val), len(test)] == [1, 2, 7]
    assert cuts[1]["target_cumulative_rows"] == 3
    ratings = events([(1, item, 4, item) for item in range(1, 101)])
    earlier, later = per_user_development_split(ratings, 0.07)
    assert (len(earlier), len(later)) == (7, 93)


def test_per_user_split_keeps_user_ties():
    ratings = events(
        [(1, 1, 4, 1), (1, 2, 4, 2), (1, 3, 4, 2), (1, 4, 5, 3), (2, 1, 4, 10), (2, 2, 5, 11)]
    )
    train, val = per_user_development_split(ratings, 0.5)
    assert len(train) == 4
    assert len(val) == 2
    assert (
        train.groupby("user_id")["timestamp"].max() < val.groupby("user_id")["timestamp"].min()
    ).all()
    assert train["timestamp"].max() > val["timestamp"].min()


def test_candidate_feasibility_excludes_all_seen_ratings_and_cold_entities():
    train = events([(1, 10, 5, 1), (1, 11, 2, 2), (2, 12, 3, 2), (3, 13, 4, 2)])
    prior = pd.concat([train, events([(1, 12, 1, 3)])], ignore_index=True)
    later = events([(1, 11, 5, 4), (1, 13, 5, 4), (1, 14, 5, 4), (2, 13, 5, 4), (4, 10, 5, 4)])
    result = partition_feasibility(train, later, prior, 4, [1, 5])
    assert result["warm_eligible_users"] == 1
    assert result["warm_relevant_pairs"] == 1
    assert result["seen_positive_pairs_excluded"] == 1
    assert result["cold_users_vs_train"] == result["new_users_vs_prior"] == 1
    assert result["cold_items_vs_train"] == result["new_items_vs_prior"] == 1
    assert result["candidates_per_eligible_user"]["median"] == 1
    assert result["eligible_users_with_at_least_k_candidates"] == {"1": 1, "5": 0}


def test_candidate_pairs_are_unique_and_include_low_rated_train_items():
    train = events([(1, 10, 5, 1), (2, 11, 2, 2)])
    later = events([(1, 10, 5, 3), (1, 10, 5, 4), (1, 11, 5, 5), (1, 11, 5, 6)])
    result = partition_feasibility(train, later, train, 4, [1])
    assert result["positive_interactions"] == 4
    assert result["seen_positive_pairs_excluded"] == 1
    assert result["warm_relevant_pairs"] == 1
    assert result["warm_eligible_users"] == 1


def test_design_comparison_does_not_use_future_test_labels():
    ratings = events(
        [
            (1, 10, 5, 1),
            (1, 11, 4, 2),
            (2, 12, 5, 3),
            (2, 13, 4, 4),
            (1, 13, 4, 5),
            (2, 10, 4, 6),
            (1, 12, 1, 7),
            (2, 11, 2, 8),
        ]
    )
    protocol = {"fractions": [0.5, 0.25, 0.25], "positive_rating_threshold": 4, "k": [1]}
    first, first_train = feasibility_report(ratings, protocol)
    changed = ratings.copy()
    changed.loc[changed["timestamp"] > 6, "rating"] = 5
    second, second_train = feasibility_report(changed, protocol)
    pd.testing.assert_frame_equal(first_train, second_train)
    assert first["development_comparison"] == second["development_comparison"]
    assert first["fixed_test_feasibility_audit_only"]["warm_relevant_pairs"] == 0
    assert second["fixed_test_feasibility_audit_only"]["warm_relevant_pairs"] == 2


def test_missing_manifest_blocks_eda_without_downloading(tmp_path, monkeypatch):
    config = tmp_path / "configs/datasets/ml1m.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"id": "ml1m", "raw_dir": "data/raw/ml1m"}), encoding="utf-8")

    def unexpected_download(*args):
        pytest.fail("EDA must not initiate a download when the D01 manifest is missing")

    monkeypatch.setattr("movie_rec.data.eda.acquire_dataset", unexpected_download)
    with pytest.raises(AcquisitionError, match="Run D01"):
        load_verified_data(tmp_path)


def test_method_statistics_and_sample(toy):
    ratings, movies, users = toy
    profile = development_summary(ratings, 4)
    assert profile["lightgcn"]["positive_edges"] == 2
    assert profile["lightgcn"]["isolated_items"] == 2
    assert profile["ease"]["item_item_shape"] == [3, 3]
    assert profile["fp_growth"]["pair_occurrences_upper_bound"] == 0
    assert (
        profile["fp_growth"]["singleton_support"]["0.01"][
            "users_with_at_least_one_frequent_singleton"
        ]
        == 2
    )
    assert profile["bpr"]["unobserved_train_items_per_user"]["min"] == 1
    overlap = overlap_sample(ratings, 4)
    assert overlap["unordered_pairs"] == 3
    assert overlap["co_rating"]["distribution"]["max"] == 1
    assert overlap["co_positive"]["zero_fraction"] == 1
    assert overlap == overlap_sample(ratings, 4)
    blocks = sparsity_blocks(ratings, users, pd.Index(movies["item_id"]))
    assert blocks["block_density"][0][0] == pytest.approx(4 / 12)
    assert blocks["sampled_interactions"] == 4
    assert blocks == sparsity_blocks(ratings, users, pd.Index(movies["item_id"]))


def test_empty_data_has_no_nonfinite_statistics(toy):
    ratings, movies, users = toy
    empty = ratings.iloc[:0]
    assert describe([])["mean"] is None
    assert descriptive_summary(empty, movies, users)["overview"]["catalog_density"] == 0
    no_entities = descriptive_summary(empty, movies.iloc[:0], users[:0])
    assert no_entities["overview"]["catalog_density"] is None
    protocol = {"fractions": [0.8, 0.1, 0.1], "positive_rating_threshold": 4, "k": [5]}
    feasibility, train = feasibility_report(empty, protocol)
    assert train.empty
    assert feasibility["fixed_test_feasibility_audit_only"]["warm_eligible_users"] == 0
    json.dumps([no_entities, feasibility, development_summary(train, 4)], allow_nan=False)
