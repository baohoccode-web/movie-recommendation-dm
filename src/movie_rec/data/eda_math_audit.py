"""Independent arithmetic and denominator checks against the measured D02 summary."""

import itertools
import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from statistics import correlation, fmean, pstdev

import numpy as np
import pandas as pd


def distribution(values) -> dict:
    """Independent linear quantiles and population standard deviation (standard library)."""
    ordered = sorted(map(float, values))
    quantiles = {
        "min": 0,
        "p01": 0.01,
        "p05": 0.05,
        "p25": 0.25,
        "median": 0.5,
        "p75": 0.75,
        "p90": 0.9,
        "p95": 0.95,
        "p99": 0.99,
        "max": 1,
    }
    if not ordered:
        return {"count": 0, "mean": None, "std": None, **dict.fromkeys(quantiles)}
    result = {"count": len(ordered), "mean": fmean(ordered), "std": pstdev(ordered)}
    for name, q in quantiles.items():
        position = q * (len(ordered) - 1)
        lower, upper = math.floor(position), math.ceil(position)
        result[name] = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return result


def verify_raw_rows(
    raw: Path, ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.Index
) -> None:
    """Cross-check every parsed value against simple raw-file decoding, with no exports."""
    with (raw / "ratings.dat").open(encoding="ascii") as source:
        for line, row in zip(source, ratings.itertuples(index=False, name=None), strict=True):
            if tuple(map(int, line.rstrip("\r\n").split("::"))) != row:
                raise ValueError("Parsed ratings differ from raw source.")
    with (raw / "movies.dat").open(encoding="latin-1") as source:
        for line, row in zip(source, movies.itertuples(index=False, name=None), strict=True):
            item, title, genres = line.rstrip("\r\n").split("::")
            if (int(item), title, genres) != row:
                raise ValueError("Parsed movie metadata differs from raw source.")
    with (raw / "users.dat").open(encoding="ascii") as source:
        for line, user in zip(source, users, strict=True):
            if int(line.split("::", 1)[0]) != user:
                raise ValueError("Parsed user catalog differs from raw source.")


def lorenz_gini(counts: list[int]) -> float | None:
    """One minus twice the trapezoid area under the Lorenz curve."""
    total = sum(counts)
    if not counts or not total:
        return None
    cumulative = sum(itertools.accumulate(sorted(counts)))
    return 1 - (2 * cumulative - total) / (len(counts) * total)


def verify_math(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    users: pd.Index,
    train: pd.DataFrame,
    summary: dict,
    readiness: dict,
) -> dict:
    """Check reported tables using independently counted numerators and explicit denominators."""
    passed = Counter()

    def check(actual, expected, family: str) -> None:
        if isinstance(expected, dict):
            for key, value in expected.items():
                check(actual[key], value, family)
            return
        if isinstance(expected, list):
            if len(actual) != len(expected):
                raise ValueError(f"{family}: sequence size differs")
            for a, b in zip(actual, expected, strict=True):
                check(a, b, family)
            return
        equal = (
            math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
            if isinstance(expected, float) and actual is not None
            else actual == expected
        )
        if not equal:
            raise ValueError(f"Independent audit failed ({family}): {actual!r} != {expected!r}")
        passed[family] += 1

    full = summary["descriptive_full"]
    dev = summary["development_train"]
    movie_ids = set(movies["item_id"])
    train_users, train_items = set(train["user_id"]), set(train["item_id"])

    def check_popularity(counts: list[int], measured: dict, family: str) -> None:
        n = len(counts)
        total = sum(counts)
        descending = sorted(counts, reverse=True)
        check(
            measured,
            {
                "items": n,
                "interactions": total,
                "gini": lorenz_gini(counts),
                "items_with_no_ratings": counts.count(0),
                "items_with_1_to_5_ratings": sum(1 <= x <= 5 for x in counts),
                "items_with_1_to_10_ratings": sum(1 <= x <= 10 for x in counts),
            },
            family,
        )
        for p in (1, 5, 10, 20):
            head = (p * n + 99) // 100
            check(
                measured["top_percent"][str(p)],
                {"items": head, "interaction_share": sum(descending[:head]) / total},
                family,
            )
        cutoff = (20 * n + 99) // 100
        check(
            measured,
            {
                "top20_min_count": descending[cutoff - 1],
                "top20_boundary_tied_items": counts.count(descending[cutoff - 1]),
                "tail80_interaction_share": sum(descending[cutoff:]) / total,
            },
            family,
        )

    for scope, frame, universe_users, universe_items, measured in (
        ("full", ratings, set(users), movie_ids, full),
        ("train", train, train_users, train_items, dev),
    ):
        user_ratings, item_ratings = defaultdict(Counter), defaultdict(Counter)
        positives = {t: set() for t in (3, 4, 5)}
        all_pairs = set()
        star_counts = Counter()
        for user, item, rating, _ in frame.itertuples(index=False, name=None):
            user_ratings[user][rating] += 1
            item_ratings[item][rating] += 1
            star_counts[rating] += 1
            all_pairs.add((user, item))
            for t in (3, 4, 5):
                if rating >= t:
                    positives[t].add((user, item))
        cells = len(universe_users) * len(universe_items)
        n = len(frame)
        check(len(all_pairs), n, f"{scope}_uniqueness")
        for result in measured["thresholds"]:
            t = result["threshold"]
            pairs = positives[t]
            uc = Counter(u for u, _ in pairs)
            ic = Counter(i for _, i in pairs)
            check(
                result,
                {
                    "positive_pairs": len(pairs),
                    "interaction_fraction": len(pairs) / n,
                    "density": len(pairs) / cells,
                    "sparsity": 1 - len(pairs) / cells,
                    "users_with_positives": len(uc),
                    "items_with_positives": len(ic),
                    "user_coverage": len(uc) / len(universe_users),
                    "item_coverage": len(ic) / len(universe_items),
                    "users_without_positives": len(universe_users) - len(uc),
                    "items_without_positives": len(universe_items) - len(ic),
                    "positives_per_user": distribution(uc[u] for u in universe_users),
                    "positives_per_item": distribution(ic[i] for i in universe_items),
                },
                f"{scope}_thresholds",
            )

        item_counts = [sum(item_ratings[i].values()) for i in universe_items]
        if scope == "full":
            rated_u = sum(bool(c) for c in user_ratings.values())
            rated_i = sum(count > 0 for count in item_counts)
            check(
                full["overview"],
                {
                    "ratings": n,
                    "catalog_users": len(universe_users),
                    "catalog_items": len(universe_items),
                    "unique_pairs": len(all_pairs),
                    "rated_users": rated_u,
                    "rated_items": rated_i,
                    "unrated_catalog_items": len(universe_items) - rated_i,
                    "catalog_matrix_cells": cells,
                    "catalog_density": n / cells,
                    "catalog_sparsity": 1 - n / cells,
                    "rated_density": n / (rated_u * rated_i),
                    "rated_sparsity": 1 - n / (rated_u * rated_i),
                },
                "density_sparsity",
            )
            check(
                full["ratings"],
                {
                    "counts": {str(k): star_counts[k] for k in range(1, 6)},
                    "fractions": {str(k): star_counts[k] / n for k in range(1, 6)},
                    "distribution": distribution(frame["rating"]),
                },
                "rating_distribution",
            )
            check_popularity(item_counts, full["popularity"], "full_catalog_popularity")
            check_popularity(
                [v for v in item_counts if v],
                full["popularity_rated_items_only"],
                "full_rated_popularity",
            )
            global_mean = sum(k * v for k, v in star_counts.items()) / n
            for entity, grouped, identifiers in (
                ("users", user_ratings, universe_users),
                ("movies", item_ratings, universe_items),
            ):
                counts = [sum(grouped[i].values()) for i in identifiers]
                nonempty = [counts for counts in grouped.values() if counts]
                means = [sum(k * v for k, v in c.items()) / sum(c.values()) for c in nonempty]
                check(
                    full[entity],
                    {
                        "activity": distribution(counts),
                        "mean_rating": distribution(means),
                        "mean_rating_minus_global_mean": distribution(
                            x - global_mean for x in means
                        ),
                        "rating_proportion_by_entity": {
                            str(star): distribution(c[star] / sum(c.values()) for c in nonempty)
                            for star in range(1, 6)
                        },
                    },
                    f"{entity}_statistics",
                )
                frequency_key = (
                    "activity_frequency" if entity == "users" else "popularity_frequency"
                )
                check(
                    full[entity][frequency_key],
                    {str(k): v for k, v in Counter(counts).items()},
                    f"{entity}_histogram",
                )
                stats = distribution(counts)
                fence = stats["p75"] + 1.5 * (stats["p75"] - stats["p25"])
                fence_key = "high_activity_iqr" if entity == "users" else "high_popularity_iqr"
                check(
                    full[entity][fence_key],
                    {"upper_fence": fence, "above_fence": sum(v > fence for v in counts)},
                    f"{entity}_outliers",
                )
                if entity == "users":
                    bins = [(0, 0), (1, 20), (21, 50), (51, 100), (101, 300), (301, math.inf)]
                    for group, (lo, hi) in zip(full[entity]["activity_groups"], bins, strict=True):
                        selected = [v for v in counts if lo <= v <= hi]
                        check(
                            group,
                            {"users": len(selected), "interactions": sum(selected)},
                            "user_activity_groups",
                        )
            rated = [
                (sum(c.values()), sum(k * v for k, v in c.items()) / sum(c.values()))
                for c in item_ratings.values()
                if c
            ]
            counts, means = zip(*rated, strict=True)
            check(
                full["movies"]["popularity_vs_mean_pearson"],
                correlation(counts, means),
                "popularity_rating_correlation",
            )
            check(
                full["movies"]["log_popularity_vs_mean_pearson"],
                correlation([math.log1p(x) for x in counts], means),
                "popularity_rating_correlation",
            )
            check(
                full["movies"]["popularity_vs_mean_spearman"],
                correlation(counts, means, method="ranked"),
                "popularity_rating_correlation",
            )
        else:
            t = dev["positive_threshold"]
            positive_pairs = positives[t]
            uc = Counter(u for u, _ in positive_pairs)
            ic = Counter(i for _, i in positive_pairs)
            degree = [uc[u] for u in universe_users]
            check_popularity(item_counts, dev["all_rating_popularity"], "train_all_popularity")
            check_popularity(
                [ic[i] for i in universe_items],
                dev["positive_popularity"],
                "train_positive_popularity",
            )
            check(
                dev["fp_growth"],
                {
                    "basket_sizes_including_empty": distribution(degree),
                    "nonempty_baskets": len(uc),
                    "single_item_baskets": degree.count(1),
                    "pair_occurrences_upper_bound": sum(math.comb(x, 2) for x in degree),
                    "triple_occurrences_upper_bound": sum(math.comb(x, 3) for x in degree),
                },
                "fp_growth",
            )
            for key, values in dev["fp_growth"]["singleton_support"].items():
                minimum = math.ceil(len(universe_users) * Fraction(key))
                frequent = {i for i, count in ic.items() if count >= minimum}
                covered = {u for u, i in positive_pairs if i in frequent}
                check(
                    values,
                    {
                        "min_users": minimum,
                        "frequent_singletons": len(frequent),
                        "users_with_at_least_one_frequent_singleton": len(covered),
                        "fraction_of_positive_users_with_frequent_singleton": len(covered)
                        / len(uc),
                    },
                    "fp_support_denominators",
                )
            neg = [len(universe_items) - sum(user_ratings[u].values()) for u in universe_users]
            check(
                dev["bpr"],
                {
                    "unobserved_train_items_per_user": distribution(neg),
                    "users_without_negative_pool": neg.count(0),
                    "positive_users_without_negative_pool": sum(
                        sum(user_ratings[u].values()) == len(universe_items) for u in uc
                    ),
                },
                "negative_pool_train_only",
            )
            items = len(universe_items)
            check(
                dev["ease"],
                {
                    "item_item_shape": [items, items],
                    "positive_items": len(ic),
                    "one_dense_float32_mib": items**2 * 4 / 2**20,
                    "one_dense_float64_mib": items**2 * 8 / 2**20,
                    "three_dense_float64_mib": items**2 * 24 / 2**20,
                    "cubic_size_proxy": items**3,
                },
                "ease_estimate",
            )
            check(
                dev["lightgcn"],
                {
                    "user_nodes": len(universe_users),
                    "item_nodes": items,
                    "positive_edges": len(positive_pairs),
                    "undirected_adjacency_nonzeros": 2 * len(positive_pairs),
                    "positive_bipartite_density": len(positive_pairs) / cells,
                    "isolated_users": len(universe_users) - len(uc),
                    "isolated_items": items - len(ic),
                    "user_degree": distribution(degree),
                    "item_degree": distribution(ic[i] for i in universe_items),
                },
                "graph_train_only",
            )
            sample = dev["item_cf"]
            chosen = np.random.default_rng(sample["seed"]).choice(
                sorted(universe_items), size=sample["sampled_items"], replace=False
            )
            observed, liked = defaultdict(set), defaultdict(set)
            selected = set(chosen)
            for u, i in all_pairs:
                if i in selected:
                    observed[i].add(u)
            for u, i in positive_pairs:
                if i in selected:
                    liked[i].add(u)
            for name, histories in (("co_rating", observed), ("co_positive", liked)):
                shared = [
                    len(histories[i] & histories[j]) for i, j in itertools.combinations(chosen, 2)
                ]
                check(
                    sample[name],
                    {
                        "distribution": distribution(shared),
                        "zero_fraction": shared.count(0) / len(shared),
                        "at_least_5_fraction": sum(x >= 5 for x in shared) / len(shared),
                    },
                    "itemcf_sample",
                )
            check(sample["unordered_pairs"], math.comb(len(chosen), 2), "itemcf_sample")
            check(
                dev["ease"]["sampled_gram_off_diagonal_density"],
                1 - sample["co_positive"]["zero_fraction"],
                "ease_estimate",
            )

    # Genre counts are per movie; genre rating rates are per assignment, not per unique event.
    for name, frame, catalog, metadata in (
        ("full", ratings, movies, full["metadata"]),
        ("train", train, movies[movies["item_id"].isin(train_items)], dev["metadata"]),
    ):
        labels = metadata["genre_labels"]
        tags, years, combinations = {}, {}, set()
        genre_counts, pairs, year_counts = Counter(), Counter(), Counter()
        for item, title, genres in catalog.itertuples(index=False, name=None):
            tags[item] = set(genres.split("|"))
            combinations.add(genres)
            genre_counts.update(tags[item])
            pairs.update(itertools.product(tags[item], repeat=2))
            match = re.search(r"\((\d{4})\)\s*$", title)
            if match:
                years[item] = int(match[1])
                year_counts[str(years[item])] += 1
        genre_events, genre_stars, genre_positive = Counter(), Counter(), Counter()
        user_tags = defaultdict(Counter)
        for u, i, rating, _ in frame.itertuples(index=False, name=None):
            for genre in tags[i]:
                genre_events[genre] += 1
                genre_stars[genre] += rating
                genre_positive[genre] += rating >= 4
                user_tags[u][genre] += 1
        proportions = [
            {g: c[g] / sum(c.values()) for g in genre_counts} for c in user_tags.values()
        ]
        check(
            metadata,
            {
                "catalog_genre_counts": {g: genre_counts[g] for g in labels},
                "genre_cooccurrence_catalog": [[pairs[a, b] for b in labels] for a in labels],
                "catalog_genres_per_movie": distribution(len(x) for x in tags.values()),
                "movies_without_known_genre": sum(not x for x in tags.values()),
                "release_year_counts": dict(year_counts),
                "missing_release_year": len(tags) - len(years),
                "release_year": distribution(years.values()),
                "distinct_genre_combinations": len(combinations),
                "genre_assignment_counts": dict(genre_events),
                "genre_mean_rating": {g: genre_stars[g] / n for g, n in genre_events.items()},
                "genre_positive4_fraction": {
                    g: genre_positive[g] / n for g, n in genre_events.items()
                },
                "mean_user_genre_assignment_share": {
                    g: fmean(p[g] for p in proportions) for g in genre_counts
                },
                "distinct_genres_per_rated_user": distribution(len(c) for c in user_tags.values()),
                "user_genre_entropy_bits": distribution(
                    -sum(v * math.log2(v) for v in p.values() if v) for p in proportions
                ),
            },
            f"{name}_genre_denominators",
        )

    temporal = full["temporal"]
    timestamps, user_times = Counter(), Counter()
    month_counts, month_stars, month_positives = Counter(), Counter(), Counter()
    month_users, month_items, month_cache = defaultdict(set), defaultdict(set), {}
    for u, i, rating, ts in ratings.itertuples(index=False, name=None):
        timestamps[ts] += 1
        user_times[u, ts] += 1
        if ts not in month_cache:
            month_cache[ts] = datetime.fromtimestamp(ts, UTC).strftime("%Y-%m")
        month = month_cache[ts]
        month_counts[month] += 1
        month_stars[month] += rating
        month_positives[month] += rating >= 4
        month_users[month].add(u)
        month_items[month].add(i)
    check(
        temporal,
        {
            "unique_timestamps": len(timestamps),
            "timestamp_groups_with_ties": sum(n > 1 for n in timestamps.values()),
            "events_in_timestamp_ties": sum(n for n in timestamps.values() if n > 1),
            "largest_timestamp_tie": max(timestamps.values()),
            "user_timestamp_groups_with_ties": sum(n > 1 for n in user_times.values()),
            "min_utc": datetime.fromtimestamp(min(timestamps), UTC).isoformat(),
            "max_utc": datetime.fromtimestamp(max(timestamps), UTC).isoformat(),
        },
        "temporal_ties",
    )
    for month in temporal["monthly"]:
        key = month["month"]
        n = month_counts[key]
        check(
            month,
            {
                "interactions": n,
                "active_users": len(month_users[key]),
                "active_items": len(month_items[key]),
                "mean_rating": month_stars[key] / n,
                "positive4_fraction": month_positives[key] / n,
            },
            "monthly_denominators",
        )
    sample = summary["sparsity_sample"]
    rng = np.random.default_rng(sample["seed"])
    sampled_users = rng.choice(sorted(users), sample["sample_users"], replace=False)
    sampled_items = rng.choice(sorted(movie_ids), sample["sample_items"], replace=False)
    ug = {u: n // sample["group_size"] for n, u in enumerate(sampled_users)}
    ig = {i: n // sample["group_size"] for n, i in enumerate(sampled_items)}
    counts = Counter(
        (ug[u], ig[i])
        for u, i, _, _ in ratings.itertuples(index=False, name=None)
        if u in ug and i in ig
    )
    u_sizes, i_sizes = Counter(ug.values()), Counter(ig.values())
    check(
        sample,
        {
            "sampled_interactions": sum(counts.values()),
            "block_density": [
                [counts[u, i] / (u_sizes[u] * i_sizes[i]) for i in sorted(i_sizes)]
                for u in sorted(u_sizes)
            ],
        },
        "sparsity_sample_blocks",
    )
    for name, actual, independent in (
        (
            "global",
            summary["temporal_feasibility"]["development_comparison"]["global"]["validation"],
            readiness["global_validation"],
        ),
        (
            "per_user",
            summary["temporal_feasibility"]["development_comparison"]["per_user"]["validation"],
            readiness["per_user_development_validation"],
        ),
        (
            "fixed_test",
            summary["temporal_feasibility"]["fixed_test_feasibility_audit_only"],
            readiness["fixed_test_feasibility_audit_only"],
        ),
    ):
        check(
            actual,
            {
                "interactions": independent["partition_events"],
                "users": independent["partition_users"],
                "items": independent["partition_items"],
                "cold_users_vs_train": independent["cold_users_vs_train"],
                "cold_items_vs_train": independent["cold_items_vs_train"],
                "new_users_vs_prior": independent["new_users_vs_prior"],
                "new_items_vs_prior": independent["new_items_vs_prior"],
                "warm_eligible_users": independent["eligible_users"],
                "warm_relevant_pairs": independent["eligible_relevant_pairs"],
                "relevant_per_eligible_user": independent["relevant_items_per_eligible_user"],
                "candidates_per_eligible_user": independent["candidates_per_eligible_user"],
                "total_candidate_scores": independent["total_candidate_scores"],
                "eligible_users_with_at_least_k_candidates": independent[
                    "eligible_users_with_at_least_k_candidates"
                ],
            },
            f"{name}_cohort_independent_sets",
        )
    return {
        "status": "pass",
        "checked_scalar_values": sum(passed.values()),
        "checks_by_family": dict(passed),
    }
