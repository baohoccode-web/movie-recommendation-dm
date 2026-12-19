"""Temporary temporal partitions and aggregate candidate feasibility for D02 only."""

import math
from fractions import Fraction

import numpy as np
import pandas as pd


def ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def describe(values) -> dict:
    """Population standard deviation and linear empirical quantiles; empty -> null."""
    array = np.asarray(values, dtype=float)
    keys = ("min", "p01", "p05", "p25", "median", "p75", "p90", "p95", "p99", "max")
    if not array.size:
        return {"count": 0, "mean": None, "std": None, **dict.fromkeys(keys)}
    quantiles = np.quantile(array, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1])
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        **dict(zip(keys, map(float, quantiles), strict=True)),
    }


def global_temporal_split(ratings: pd.DataFrame, fractions: list[float]) -> tuple:
    """At each cumulative ceil(n*f) rank, keep all equal timestamps on the earlier side."""
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or not math.isclose(sum(fractions), 1):
        raise ValueError("Expected three positive fractions summing to one.")
    timestamps = np.sort(ratings["timestamp"].to_numpy())
    n = len(timestamps)
    if not n:
        return ratings.copy(), ratings.copy(), ratings.copy(), []
    boundaries = []
    # JSON decimal fractions are exact ranks, not binary-floating-point approximations.
    exact = [Fraction(str(fraction)) for fraction in fractions]
    for fraction in (exact[0], sum(exact[:2])):
        target = math.ceil(n * fraction)
        cutoff = int(timestamps[target - 1])
        before = int(np.searchsorted(timestamps, cutoff, side="left"))
        through = int(np.searchsorted(timestamps, cutoff, side="right"))
        boundaries.append(
            {
                "target_cumulative_rows": target,
                "timestamp": cutoff,
                "utc": pd.to_datetime(cutoff, unit="s", utc=True).isoformat(),
                "tied_rows": through - before,
                "actual_cumulative_rows": through,
                "overshoot_rows": through - target,
            }
        )
    start, end = (boundary["timestamp"] for boundary in boundaries)
    ts = ratings["timestamp"]
    return ratings[ts <= start], ratings[(ts > start) & (ts <= end)], ratings[ts > end], boundaries


def per_user_development_split(ratings: pd.DataFrame, fraction: float | Fraction) -> tuple:
    """Compare a local chronological cutoff in development data, preserving user-time ties."""
    if not 0 < fraction < 1:
        raise ValueError("Development train fraction must be between zero and one.")
    ordered = ratings.sort_values(["user_id", "timestamp"])
    groups = ordered.groupby("user_id", sort=False)["timestamp"]
    sizes = groups.transform("size")
    exact = Fraction(str(fraction))
    target_ranks = sizes.map({size: math.ceil(int(size) * exact) for size in sizes.unique()})
    cutoff_rows = groups.cumcount() == (target_ranks - 1)
    cutoffs = ordered.loc[cutoff_rows].set_index("user_id")["timestamp"]
    earlier = ordered["timestamp"] <= ordered["user_id"].map(cutoffs)
    return ordered[earlier], ordered[~earlier]


def partition_feasibility(
    train: pd.DataFrame,
    partition: pd.DataFrame,
    prior: pd.DataFrame,
    threshold: int,
    k_values: list[int],
) -> dict:
    """Count warm relevance with the draft all-rated train catalog and prior-seen exclusion."""
    train_users = pd.Index(train["user_id"].unique())
    catalog = pd.Index(train["item_id"].unique())
    positive_users = pd.Index(train.loc[train["rating"] >= threshold, "user_id"].unique())
    prior_users = pd.Index(prior["user_id"].unique())
    prior_items = pd.Index(prior["item_id"].unique())
    partition_users = pd.Index(partition["user_id"].unique())
    partition_items = pd.Index(partition["item_id"].unique())
    positives = partition[partition["rating"] >= threshold]
    warm = positives.loc[
        positives["user_id"].isin(positive_users) & positives["item_id"].isin(catalog),
        ["user_id", "item_id"],
    ].drop_duplicates()
    seen_pairs = pd.MultiIndex.from_frame(prior[["user_id", "item_id"]].drop_duplicates())
    seen = pd.MultiIndex.from_frame(warm[["user_id", "item_id"]]).isin(seen_pairs)
    relevant = warm.loc[~seen]
    relevant_per_user = relevant.groupby("user_id").size()
    seen_candidate_counts = (
        prior[prior["item_id"].isin(catalog)]
        .groupby("user_id")["item_id"]
        .nunique()
        .reindex(relevant_per_user.index, fill_value=0)
    )
    candidate_sizes = len(catalog) - seen_candidate_counts
    new_users = len(partition_users.difference(prior_users))
    new_items = len(partition_items.difference(prior_items))
    cold_users = len(partition_users.difference(train_users))
    cold_items = len(partition_items.difference(catalog))
    return {
        "interactions": len(partition),
        "users": len(partition_users),
        "items": len(partition_items),
        "new_users_vs_prior": new_users,
        "new_items_vs_prior": new_items,
        "new_user_fraction": ratio(new_users, len(partition_users)),
        "new_item_fraction": ratio(new_items, len(partition_items)),
        "cold_users_vs_train": cold_users,
        "cold_items_vs_train": cold_items,
        "cold_user_fraction": ratio(cold_users, len(partition_users)),
        "cold_item_fraction": ratio(cold_items, len(partition_items)),
        "cold_user_interactions": int((~partition["user_id"].isin(train_users)).sum()),
        "cold_item_interactions": int((~partition["item_id"].isin(catalog)).sum()),
        "positive_interactions": len(positives),
        "train_catalog_items": len(catalog),
        "train_positive_users": len(positive_users),
        "seen_positive_pairs_excluded": int(seen.sum()),
        "warm_relevant_pairs": len(relevant),
        "warm_eligible_users": len(relevant_per_user),
        "warm_eligible_user_fraction": ratio(len(relevant_per_user), len(partition_users)),
        "relevant_per_eligible_user": describe(relevant_per_user),
        "candidates_per_eligible_user": describe(candidate_sizes),
        "eligible_users_with_at_least_k_candidates": {
            str(k): int((candidate_sizes >= k).sum()) for k in k_values
        },
        "total_candidate_scores": int(candidate_sizes.sum()),
    }


def feasibility_report(ratings: pd.DataFrame, protocol: dict) -> tuple:
    """Compare methods only within development; audit the fixed test partition separately."""
    fractions = protocol["fractions"]
    threshold = protocol["positive_rating_threshold"]
    k_values = protocol["k"]
    train, validation, test, boundaries = global_temporal_split(ratings, fractions)
    development = pd.concat([train, validation], ignore_index=True)
    exact = [Fraction(str(fraction)) for fraction in fractions]
    local_train, local_validation = per_user_development_split(
        development,
        exact[0] / sum(exact[:2]),
    )
    comparison = {}
    for name, earlier, later in (
        ("global", train, validation),
        ("per_user", local_train, local_validation),
    ):
        comparison[name] = {
            "train_interactions": len(earlier),
            "train_users": int(earlier["user_id"].nunique()),
            "train_items": int(earlier["item_id"].nunique()),
            "validation": partition_feasibility(earlier, later, earlier, threshold, k_values),
            "validation_events_before_latest_global_train_event": (
                int((later["timestamp"] < earlier["timestamp"].max()).sum()) if len(earlier) else 0
            ),
            "validation_events_at_latest_global_train_event": (
                int((later["timestamp"] == earlier["timestamp"].max()).sum()) if len(earlier) else 0
            ),
            "validation_events_sharing_any_train_timestamp": int(
                later["timestamp"].isin(earlier["timestamp"]).sum()
            ),
        }
    return {
        "status": "exploratory_pending_review",
        "fractions": fractions,
        "threshold": threshold,
        "tie_policy": "all events at cumulative ceil(n*f) rank timestamp go to earlier partition",
        "boundaries": boundaries,
        "development_comparison": comparison,
        "fixed_test_feasibility_audit_only": partition_feasibility(
            train,
            test,
            development,
            threshold,
            k_values,
        ),
    }, train
