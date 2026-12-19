"""Read-only MovieLens 1M descriptive and development-only research statistics."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from movie_rec.data.acquisition import MANIFEST, AcquisitionError, acquire_dataset
from movie_rec.data.eda_temporal import describe, ratio
from movie_rec.data.validation import GENRES

THRESHOLDS = (3, 4, 5)
SAMPLE_SEED = 42


def load_verified_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index, dict]:
    """Reuse D01's manifest, validation and raw encoding. Never acquire an absent release."""
    config_path = root / "configs/datasets/ml1m.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = root / config["raw_dir"]
    if not (raw / MANIFEST).is_file():
        raise AcquisitionError("Run D01 and review its manifest before starting EDA.")
    manifest = acquire_dataset(config_path, root)
    if not manifest["validation"]["valid"]:
        raise AcquisitionError("D01 validation failed.")

    ratings = pd.read_csv(
        raw / "ratings.dat",
        sep="::",
        engine="python",
        encoding="ascii",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype="int64",
    )
    movies = pd.read_csv(
        raw / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        header=None,
        names=["item_id", "title", "genres"],
        dtype={"item_id": "int64", "title": str, "genres": str},
        keep_default_na=False,
    )
    # Only identifiers are needed for the catalog denominator; never load demographics.
    users = pd.Index(
        pd.read_csv(
            raw / "users.dat",
            sep="::",
            engine="python",
            encoding="ascii",
            header=None,
            usecols=[0],
            dtype="int64",
        )[0],
        name="user_id",
    )
    actual = (
        len(ratings),
        len(movies),
        len(users),
        ratings["user_id"].nunique(),
        ratings["item_id"].nunique(),
        len(ratings.drop_duplicates(["user_id", "item_id"])),
    )
    validation = manifest["validation"]
    counts = validation["counts"]
    expected = (
        validation["tables"]["ratings.dat"]["records"],
        counts["catalog_movies"],
        counts["catalog_users"],
        counts["rated_users"],
        counts["rated_movies"],
        counts["unique_user_item_pairs"],
    )
    if actual != expected:
        raise AcquisitionError("Parsed EDA counts do not match the D01 manifest.")
    return ratings, movies, users, manifest


def gini(values) -> float | None:
    """Gini of nonnegative counts, with zero-total concentration undefined."""
    ordered = np.sort(np.asarray(values, dtype=float))
    n = len(ordered)
    total = ordered.sum()
    if not n or not total:
        return None
    return float(
        np.clip(2 * np.dot(np.arange(1, n + 1), ordered) / (n * total) - (n + 1) / n, 0, 1)
    )


def frequency(values: pd.Series) -> dict:
    return {str(key): int(count) for key, count in values.value_counts().sort_index().items()}


def threshold_summary(ratings: pd.DataFrame, users: pd.Index, items: pd.Index) -> list[dict]:
    """Use the same all-observed/catalog denominator for every positive threshold."""
    results = []
    for threshold in THRESHOLDS:
        positive = ratings.loc[
            ratings["rating"] >= threshold, ["user_id", "item_id"]
        ].drop_duplicates()
        user_degree = positive.groupby("user_id").size().reindex(users, fill_value=0)
        item_degree = positive.groupby("item_id").size().reindex(items, fill_value=0)
        density = ratio(len(positive), len(users) * len(items))
        results.append(
            {
                "threshold": threshold,
                "positive_pairs": len(positive),
                "interaction_fraction": ratio(len(positive), len(ratings)),
                "density": density,
                "sparsity": 1 - density if density is not None else None,
                "users_with_positives": int((user_degree > 0).sum()),
                "items_with_positives": int((item_degree > 0).sum()),
                "user_coverage": ratio((user_degree > 0).sum(), len(users)),
                "item_coverage": ratio((item_degree > 0).sum(), len(items)),
                "users_without_positives": int((user_degree == 0).sum()),
                "items_without_positives": int((item_degree == 0).sum()),
                "positives_per_user": describe(user_degree),
                "positives_per_item": describe(item_degree),
            }
        )
    return results


def popularity_summary(counts: pd.Series) -> dict:
    """Concentration over all supplied items, including explicitly unrated items."""
    descending = np.sort(counts.to_numpy())[::-1]
    total = int(descending.sum())
    top = {}
    for percent in (1, 5, 10, 20):
        n = math.ceil(percent * len(descending) / 100)
        top[str(percent)] = {
            "items": n,
            "interaction_share": ratio(int(descending[:n].sum()), total),
        }
    head = math.ceil(0.2 * len(descending))
    return {
        "items": len(descending),
        "interactions": total,
        "gini": gini(descending),
        "top_percent": top,
        "top20_min_count": int(descending[head - 1]) if head else None,
        "top20_boundary_tied_items": int((descending == descending[head - 1]).sum()) if head else 0,
        "items_with_no_ratings": int((descending == 0).sum()),
        "items_with_1_to_5_ratings": int(((descending >= 1) & (descending <= 5)).sum()),
        "items_with_1_to_10_ratings": int(((descending >= 1) & (descending <= 10)).sum()),
        "tail80_interaction_share": ratio(int(descending[head:].sum()), total),
    }


def correlation(first: pd.Series, second: pd.Series) -> float | None:
    if len(first) < 2 or first.nunique() < 2 or second.nunique() < 2:
        return None
    return float(first.corr(second))


def activity_groups(counts: pd.Series) -> list[dict]:
    groups = (
        ("0", 0, 0),
        ("1-20", 1, 20),
        ("21-50", 21, 50),
        ("51-100", 51, 100),
        ("101-300", 101, 300),
        ("301+", 301, math.inf),
    )
    return [
        {"group": name, "users": int(mask.sum()), "interactions": int(counts[mask].sum())}
        for name, low, high in groups
        for mask in [(counts >= low) & (counts <= high)]
    ]


def high_iqr_outliers(counts: pd.Series) -> dict:
    if counts.empty:
        return {"upper_fence": None, "above_fence": 0}
    q1, q3 = np.quantile(counts, [0.25, 0.75])
    fence = float(q3 + 1.5 * (q3 - q1))
    return {"upper_fence": fence, "above_fence": int((counts > fence).sum())}


def rating_entity_summary(ratings: pd.DataFrame, entity: str, entities: pd.Index) -> dict:
    group = ratings.groupby(entity)["rating"]
    averages = group.mean()
    proportions = pd.crosstab(ratings[entity], ratings["rating"]).reindex(
        index=averages.index,
        columns=range(1, 6),
        fill_value=0,
    )
    proportions = proportions.div(proportions.sum(axis=1), axis=0)
    overall_mean = float(ratings["rating"].mean()) if len(ratings) else None
    return {
        "activity": describe(group.size().reindex(entities, fill_value=0)),
        "mean_rating": describe(averages),
        "mean_rating_minus_global_mean": describe(averages - overall_mean if len(averages) else []),
        "rating_proportion_by_entity": {
            str(star): describe(proportions[star]) for star in range(1, 6)
        },
    }


def genre_metadata(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Aggregate multi-label metadata and user preferences without persisting entity rows."""
    genres = movies[["item_id", "genres"]].assign(genre=movies["genres"].str.split("|"))
    genres = genres[["item_id", "genre"]].explode("genre").drop_duplicates()
    genres = genres[genres["genre"].isin(GENRES)]
    labels = sorted(GENRES)
    incidence = pd.crosstab(genres["item_id"], genres["genre"]).reindex(
        columns=labels, fill_value=0
    )
    incidence = incidence.reindex(index=movies["item_id"], fill_value=0)
    matrix = incidence.to_numpy(dtype=np.int64)
    combinations = matrix.T @ matrix  # Only the 18 by 18 genre matrix is dense.
    year_text = movies["title"].str.extract(r"\((\d{4})\)\s*$", expand=False)
    years = pd.to_numeric(year_text, errors="coerce")
    year_map = pd.Series(years.to_numpy(), index=movies["item_id"])
    rating_year = pd.to_datetime(ratings["timestamp"], unit="s", utc=True).dt.year
    before_release_year = rating_year < ratings["item_id"].map(year_map)
    tagged = ratings[["user_id", "item_id", "rating"]].merge(genres, on="item_id", how="inner")
    by_genre = tagged.groupby("genre")["rating"]
    per_user_genre = tagged.groupby(["user_id", "genre"]).size().unstack(fill_value=0)
    preferences = per_user_genre.div(per_user_genre.sum(axis=1), axis=0)
    # Shannon entropy in bits, treating each genre assignment with equal weight.
    prob = preferences.to_numpy(dtype=float)
    log_prob = np.log2(prob, out=np.zeros_like(prob), where=prob > 0)
    entropy = -(prob * log_prob).sum(axis=1)
    positive_by_genre = tagged.loc[tagged["rating"] >= 4].groupby("genre").size()
    return {
        "genre_labels": labels,
        "catalog_genre_counts": {g: int(incidence[g].sum()) for g in labels},
        "genre_cooccurrence_catalog": combinations.tolist(),
        "catalog_genres_per_movie": describe(matrix.sum(axis=1)),
        "movies_without_known_genre": int((matrix.sum(axis=1) == 0).sum()),
        "release_year_counts": {
            str(int(y)): int(n) for y, n in years.value_counts().sort_index().items()
        },
        "missing_release_year": int(years.isna().sum()),
        "release_year": describe(years.dropna()),
        "ratings_before_title_release_year": int(before_release_year.sum()),
        "distinct_genre_combinations": int(movies["genres"].nunique()),
        "genre_assignment_counts": {g: int(n) for g, n in by_genre.size().items()},
        "genre_mean_rating": {g: float(v) for g, v in by_genre.mean().items()},
        "genre_positive4_fraction": {
            g: ratio(int(positive_by_genre.get(g, 0)), int(n)) for g, n in by_genre.size().items()
        },
        "mean_user_genre_assignment_share": {g: float(v) for g, v in preferences.mean().items()},
        "distinct_genres_per_rated_user": describe((per_user_genre > 0).sum(axis=1)),
        "user_genre_entropy_bits": describe(entropy),
    }


def time_summary(ratings: pd.DataFrame) -> dict:
    utc = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    month = utc.dt.strftime("%Y-%m")
    monthly = ratings.groupby(month).agg(
        interactions=("rating", "size"),
        active_users=("user_id", "nunique"),
        active_items=("item_id", "nunique"),
        mean_rating=("rating", "mean"),
    )
    monthly["positive4_fraction"] = ratings["rating"].ge(4).groupby(month).mean()
    tie_sizes = ratings.groupby("timestamp").size()
    user_ties = ratings.groupby(["user_id", "timestamp"]).size()
    return {
        "min_utc": utc.min().isoformat() if len(utc) else None,
        "max_utc": utc.max().isoformat() if len(utc) else None,
        "unique_timestamps": len(tie_sizes),
        "timestamp_groups_with_ties": int((tie_sizes > 1).sum()),
        "events_in_timestamp_ties": int(tie_sizes[tie_sizes > 1].sum()),
        "largest_timestamp_tie": int(tie_sizes.max()) if len(tie_sizes) else 0,
        "user_timestamp_groups_with_ties": int((user_ties > 1).sum()),
        "monthly": [
            {
                "month": key,
                "interactions": int(row["interactions"]),
                "active_users": int(row["active_users"]),
                "active_items": int(row["active_items"]),
                "mean_rating": float(row["mean_rating"]),
                "positive4_fraction": float(row["positive4_fraction"]),
            }
            for key, row in monthly.iterrows()
        ],
    }


def entity_counts(ratings: pd.DataFrame, users: pd.Index, movies: pd.DataFrame) -> tuple:
    return (
        ratings.groupby("user_id").size().reindex(users, fill_value=0),
        ratings.groupby("item_id").size().reindex(movies["item_id"], fill_value=0),
    )


def descriptive_summary(ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.Index) -> dict:
    user_counts, movie_counts = entity_counts(ratings, users, movies)
    rated_items = int((movie_counts > 0).sum())
    rated_users = int((user_counts > 0).sum())
    pairs = len(ratings.drop_duplicates(["user_id", "item_id"]))
    density = ratio(pairs, len(users) * len(movies))
    rated_density = ratio(pairs, rated_users * rated_items)
    rating_counts = ratings["rating"].value_counts().reindex(range(1, 6), fill_value=0)
    item_stats = ratings.groupby("item_id")["rating"].agg(["size", "mean"])
    return {
        "overview": {
            "ratings": len(ratings),
            "catalog_users": len(users),
            "catalog_items": len(movies),
            "rated_users": rated_users,
            "rated_items": rated_items,
            "unrated_catalog_items": len(movies) - rated_items,
            "unique_pairs": pairs,
            "catalog_matrix_shape": [len(users), len(movies)],
            "catalog_matrix_cells": len(users) * len(movies),
            "catalog_density": density,
            "catalog_sparsity": 1 - density if density is not None else None,
            "rated_matrix_shape": [rated_users, rated_items],
            "rated_density": rated_density,
            "rated_sparsity": 1 - rated_density if rated_density is not None else None,
        },
        "ratings": {
            "distribution": describe(ratings["rating"]),
            "counts": {str(i): int(n) for i, n in rating_counts.items()},
            "fractions": {str(i): ratio(n, len(ratings)) for i, n in rating_counts.items()},
        },
        "users": {
            **rating_entity_summary(ratings, "user_id", users),
            "activity_groups": activity_groups(user_counts),
            "activity_frequency": frequency(user_counts),
            "high_activity_iqr": high_iqr_outliers(user_counts),
        },
        "movies": {
            **rating_entity_summary(ratings, "item_id", pd.Index(movies["item_id"])),
            "popularity_frequency": frequency(movie_counts),
            "high_popularity_iqr": high_iqr_outliers(movie_counts),
            "popularity_vs_mean_pearson": correlation(item_stats["size"], item_stats["mean"]),
            "log_popularity_vs_mean_pearson": correlation(
                np.log1p(item_stats["size"]), item_stats["mean"]
            ),
            "popularity_vs_mean_spearman": correlation(
                item_stats["size"].rank(), item_stats["mean"].rank()
            ),
        },
        "metadata": genre_metadata(ratings, movies),
        "temporal": time_summary(ratings),
        "thresholds": threshold_summary(ratings, users, pd.Index(movies["item_id"])),
        "popularity": popularity_summary(movie_counts),
        "popularity_rated_items_only": popularity_summary(movie_counts[movie_counts > 0]),
    }


def overlap_sample(train: pd.DataFrame, threshold: int, seed: int = SAMPLE_SEED) -> dict:
    """Exact intersections on uniformly sampled existing items, no dense interaction matrix."""
    all_items = np.sort(train["item_id"].unique())
    sampled = np.random.default_rng(seed).choice(
        all_items, size=min(256, len(all_items)), replace=False
    )
    selected = train[train["item_id"].isin(sampled)]
    all_users = selected.groupby("item_id")["user_id"].agg(set).to_dict()
    positive_users = (
        selected[selected["rating"] >= threshold].groupby("item_id")["user_id"].agg(set).to_dict()
    )
    co_rating, co_positive = [], []
    for left, right in itertools.combinations(sampled, 2):
        co_rating.append(len(all_users[left] & all_users[right]))
        co_positive.append(len(positive_users.get(left, set()) & positive_users.get(right, set())))

    def overlap_stats(counts: list[int]) -> dict:
        array = np.asarray(counts)
        return {
            "distribution": describe(counts),
            "zero_fraction": ratio((array == 0).sum(), len(array)),
            "at_least_5_fraction": ratio((array >= 5).sum(), len(array)),
        }

    return {
        "seed": seed,
        "sampled_items": len(sampled),
        "eligible_items": len(all_items),
        "unordered_pairs": len(co_rating),
        "co_rating": overlap_stats(co_rating),
        "co_positive": overlap_stats(co_positive),
    }


def development_summary(train: pd.DataFrame, threshold: int) -> dict:
    """Method-specific evidence based exclusively on the fixed draft training window."""
    users = pd.Index(train["user_id"].unique())
    items = pd.Index(train["item_id"].unique())
    positive = train.loc[train["rating"] >= threshold, ["user_id", "item_id"]].drop_duplicates()
    user_degree = positive.groupby("user_id").size().reindex(users, fill_value=0)
    item_degree = positive.groupby("item_id").size().reindex(items, fill_value=0)
    all_user_counts = train.groupby("user_id")["item_id"].nunique().reindex(users, fill_value=0)
    all_item_counts = train.groupby("item_id").size().reindex(items, fill_value=0)
    n_items = len(items)
    support = {}
    for fraction in (0.01, 0.02, 0.05):
        minimum = math.ceil(fraction * len(users))
        frequent = item_degree[(item_degree >= minimum) & (item_degree > 0)].index
        covered_users = positive.loc[positive["item_id"].isin(frequent), "user_id"].nunique()
        support[str(fraction)] = {
            "min_users": minimum,
            "frequent_singletons": len(frequent),
            "users_with_at_least_one_frequent_singleton": int(covered_users),
            "fraction_of_positive_users_with_frequent_singleton": ratio(
                covered_users, (user_degree > 0).sum()
            ),
        }
    overlap = overlap_sample(train, threshold)
    zero_overlap = overlap["co_positive"]["zero_fraction"]
    return {
        "train_interactions": len(train),
        "train_users": len(users),
        "train_items": n_items,
        "positive_threshold": threshold,
        "thresholds": threshold_summary(train, users, items),
        "all_rating_popularity": popularity_summary(all_item_counts),
        "positive_popularity": popularity_summary(item_degree),
        "positive_user_activity_groups": activity_groups(user_degree),
        "item_cf": overlap,
        "fp_growth": {
            "basket_sizes_including_empty": describe(user_degree),
            "nonempty_baskets": int((user_degree > 0).sum()),
            "single_item_baskets": int((user_degree == 1).sum()),
            "singleton_support": support,
            "pair_occurrences_upper_bound": sum(math.comb(int(n), 2) for n in user_degree),
            "triple_occurrences_upper_bound": sum(math.comb(int(n), 3) for n in user_degree),
        },
        "bpr": {
            "unobserved_train_items_per_user": describe(n_items - all_user_counts),
            "users_without_negative_pool": int((all_user_counts == n_items).sum()),
            "positive_users_without_negative_pool": int(
                ((all_user_counts == n_items) & (user_degree > 0)).sum()
            ),
        },
        "ease": {
            "item_item_shape": [n_items, n_items],
            "positive_items": int((item_degree > 0).sum()),
            "sampled_gram_off_diagonal_density": 1 - zero_overlap
            if zero_overlap is not None
            else None,
            "one_dense_float32_mib": n_items**2 * 4 / 2**20,
            "one_dense_float64_mib": n_items**2 * 8 / 2**20,
            "three_dense_float64_mib": n_items**2 * 24 / 2**20,
            "cubic_size_proxy": n_items**3,
        },
        "lightgcn": {
            "user_nodes": len(users),
            "item_nodes": n_items,
            "positive_edges": len(positive),
            "undirected_adjacency_nonzeros": 2 * len(positive),
            "positive_bipartite_density": ratio(len(positive), len(users) * n_items),
            "isolated_users": int((user_degree == 0).sum()),
            "isolated_items": int((item_degree == 0).sum()),
            "user_degree": describe(user_degree),
            "item_degree": describe(item_degree),
        },
    }


def sparsity_blocks(ratings: pd.DataFrame, users: pd.Index, items: pd.Index) -> dict:
    """Sample up to 240 users/items and store only group-by-group cell densities (no IDs)."""
    rng = np.random.default_rng(SAMPLE_SEED)
    sample_users = rng.choice(np.sort(users.to_numpy()), min(len(users), 240), replace=False)
    sample_items = rng.choice(np.sort(items.to_numpy()), min(len(items), 240), replace=False)
    user_groups = pd.Series(np.arange(len(sample_users)) // 20, index=sample_users)
    item_groups = pd.Series(np.arange(len(sample_items)) // 20, index=sample_items)
    selected = ratings[
        ratings["user_id"].isin(sample_users) & ratings["item_id"].isin(sample_items)
    ]
    counts = pd.crosstab(selected["user_id"].map(user_groups), selected["item_id"].map(item_groups))
    user_sizes = user_groups.value_counts().sort_index()
    item_sizes = item_groups.value_counts().sort_index()
    matrix = counts.reindex(
        index=user_sizes.index, columns=item_sizes.index, fill_value=0
    ).to_numpy()
    denominators = np.outer(user_sizes.to_numpy(), item_sizes.to_numpy())
    densities = np.divide(
        matrix, denominators, out=np.zeros_like(matrix, dtype=float), where=denominators > 0
    )
    return {
        "seed": SAMPLE_SEED,
        "sample_users": len(sample_users),
        "sample_items": len(sample_items),
        "group_size": 20,
        "sampled_interactions": len(selected),
        "block_density": densities.tolist(),
    }
