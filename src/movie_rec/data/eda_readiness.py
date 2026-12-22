"""D02 review: independent cohort accounting and development-cutoff sensitivity.

All user/item sets stay in memory. The report contains only aggregate statistics.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import pandas as pd

from movie_rec.data.acquisition import sha256
from movie_rec.data.eda import load_verified_data
from movie_rec.data.eda_math_audit import distribution, verify_math, verify_raw_rows
from movie_rec.data.eda_temporal import global_temporal_split, per_user_development_split, ratio


def _histories(events: pd.DataFrame, threshold: int) -> tuple:
    seen, positive = defaultdict(set), defaultdict(set)
    counts, rating_sums = Counter(), Counter()
    first, last = {}, {}
    for user, item, rating, timestamp in events[
        ["user_id", "item_id", "rating", "timestamp"]
    ].itertuples(index=False, name=None):
        seen[user].add(item)
        if rating >= threshold:
            positive[user].add(item)
        counts[user] += 1
        rating_sums[user] += rating
        first[user] = min(first.get(user, timestamp), timestamp)
        last[user] = max(last.get(user, timestamp), timestamp)
    return dict(seen), dict(positive), counts, rating_sums, first, last


def cohort_audit(
    train: pd.DataFrame,
    partition: pd.DataFrame,
    prior: pd.DataFrame,
    threshold: int,
    k_values: list[int],
    *,
    include_profiles: bool = True,
) -> dict:
    """Count warm eligibility independently, with optional extended cohort profiles."""
    train_seen, train_pos, train_counts, train_sums, first, last = _histories(train, threshold)
    part_seen, part_pos, part_counts, _, _, _ = _histories(partition, threshold)
    prior_seen = train_seen if prior is train else _histories(prior, threshold)[0]
    train_users, active_users = set(train_seen), set(part_seen)
    positive_users = set(train_pos)
    catalog = set().union(*train_seen.values())
    prior_catalog = set().union(*prior_seen.values())
    active_items = set().union(*part_seen.values())
    universe = train_users | active_users
    groups = {
        key: set()
        for key in (
            "no_partition_events",
            "cold_user_no_train_rating",
            "observed_user_no_train_positive",
            "no_partition_positive",
            "positive_items_all_cold",
            "in_catalog_positives_all_previously_seen",
            "eligible",
        )
    }
    candidate_sizes, relevant_sizes = {}, {}
    relevant_items = set()
    pair_funnel = Counter()
    flags = Counter()
    for user in sorted(universe):
        positives = part_pos.get(user, set())
        known = positives & catalog
        seen_before = prior_seen.get(user, set())
        relevant = known - seen_before
        if user not in active_users:
            reason = "no_partition_events"
        elif user not in train_users:
            reason = "cold_user_no_train_rating"
        elif user not in positive_users:
            reason = "observed_user_no_train_positive"
        elif not positives:
            reason = "no_partition_positive"
        elif not known:
            reason = "positive_items_all_cold"
        elif not relevant:
            reason = "in_catalog_positives_all_previously_seen"
        else:
            reason = "eligible"
        groups[reason].add(user)
        if user in active_users:
            flags["no_train_rating"] += user not in train_users
            flags["no_train_positive_including_cold"] += user not in positive_users
            flags["no_partition_positive"] += not positives
            flags["has_positives_but_none_in_train_catalog"] += bool(positives and not known)
            flags["has_in_catalog_positives_but_all_seen"] += bool(known and not relevant)
            pair_funnel["all_partition_positive_pairs"] += len(positives)
            if user in positive_users:
                pair_funnel["with_train_positive_history"] += len(positives)
                pair_funnel["also_in_train_catalog"] += len(known)
                pair_funnel["previously_seen_excluded"] += len(known & seen_before)
                pair_funnel["relevant_pairs"] += len(relevant)
        if reason == "eligible":
            candidate_sizes[user] = len(catalog - seen_before)
            relevant_sizes[user] = len(relevant)
            relevant_items.update(relevant)
            assert 0 < relevant_sizes[user] <= candidate_sizes[user]

    eligible = groups["eligible"]
    warm_active = active_users & train_users
    exclusions = [
        {
            "reason": name,
            "users": len(members),
            "partition_events": sum(part_counts[u] for u in members),
            "partition_positive_pairs": sum(len(part_pos.get(u, ())) for u in members),
            "fraction_of_partition_users": ratio(len(members & active_users), len(active_users)),
        }
        for name, members in groups.items()
    ]
    assert sum(row["users"] for row in exclusions) == len(universe)
    assert sum(row["partition_events"] for row in exclusions) == len(partition)
    report = {
        "universe_train_or_partition_users": len(universe),
        "train_events": len(train),
        "train_users": len(train_users),
        "train_positive_users": len(positive_users),
        "train_catalog_items": len(catalog),
        "partition_events": len(partition),
        "partition_users": len(active_users),
        "partition_items": len(active_items),
        "cold_users_vs_train": len(active_users - train_users),
        "cold_items_vs_train": len(active_items - catalog),
        "new_users_vs_prior": len(active_users - set(prior_seen)),
        "new_items_vs_prior": len(active_items - prior_catalog),
        "exclusive_exclusion_funnel": exclusions,
        "nonexclusive_flags_among_partition_users": dict(flags),
        "positive_pair_funnel": {
            key: pair_funnel[key]
            for key in (
                "all_partition_positive_pairs",
                "with_train_positive_history",
                "also_in_train_catalog",
                "previously_seen_excluded",
                "relevant_pairs",
            )
        },
        "eligible_users": len(eligible),
        "eligible_fraction_of_partition_users": ratio(len(eligible), len(active_users)),
        "eligible_fraction_of_train_positive_users": ratio(len(eligible), len(positive_users)),
        "eligible_fraction_of_observed_warm_partition_users": ratio(
            len(eligible), len(warm_active)
        ),
        "eligible_partition_events": sum(part_counts[u] for u in eligible),
        "eligible_partition_event_fraction": ratio(
            sum(part_counts[u] for u in eligible), len(partition)
        ),
        "eligible_relevant_pairs": sum(relevant_sizes.values()),
        "distinct_relevant_items": len(relevant_items),
        "relevant_items_per_eligible_user": distribution(relevant_sizes.values()),
        "candidates_per_eligible_user": distribution(candidate_sizes.values()),
        "total_candidate_scores": sum(candidate_sizes.values()),
        "eligible_users_with_at_least_k_candidates": {
            str(k): sum(n >= k for n in candidate_sizes.values()) for k in k_values
        },
        "eligible_users_with_at_least_k_relevant_items": {
            str(k): sum(n >= k for n in relevant_sizes.values()) for k in k_values
        },
        "relevant_fraction_of_candidate_pairs": ratio(
            sum(relevant_sizes.values()), sum(candidate_sizes.values())
        ),
    }
    if not include_profiles:
        return report

    cutoff = max(last.values(), default=0)

    def profile(members: set) -> dict:
        observed = members & train_users
        pos = members & positive_users
        return {
            "users": len(members),
            "train_observed_users": len(observed),
            "train_positive_users": len(pos),
            "partition_active_users": len(members & active_users),
            "train_rating_count": distribution(train_counts[u] for u in members),
            "train_positive_count": distribution(len(train_pos.get(u, ())) for u in members),
            "train_mean_rating_observed_only": distribution(
                train_sums[u] / train_counts[u] for u in observed
            ),
            "train_positive_fraction_observed_only": distribution(
                len(train_pos.get(u, ())) / train_counts[u] for u in observed
            ),
            "days_since_last_train_rating_observed_only": distribution(
                (cutoff - last[u]) / 86400 for u in observed
            ),
            "train_history_span_days_observed_only": distribution(
                (last[u] - first[u]) / 86400 for u in observed
            ),
            "partition_rating_count_including_zeros": distribution(part_counts[u] for u in members),
            "partition_positive_count_including_zeros": distribution(
                len(part_pos.get(u, ())) for u in members
            ),
        }

    cohorts = {
        "all_train_users": train_users,
        "all_train_positive_users": positive_users,
        "all_partition_users": active_users,
        "warm_observed_partition_users": warm_active,
        "warm_observed_partition_ineligible": warm_active - eligible,
        "train_positive_not_eligible": positive_users - eligible,
        "eligible": eligible,
        "cold_partition_users": active_users - train_users,
    }
    profiles = {name: profile(members) for name, members in cohorts.items()}
    metrics = {}
    for metric in (
        "train_rating_count",
        "train_positive_count",
        "train_mean_rating_observed_only",
        "train_positive_fraction_observed_only",
        "days_since_last_train_rating_observed_only",
    ):
        a = profiles["eligible"][metric]
        b = profiles["train_positive_not_eligible"][metric]
        denominator = (
            math.sqrt((a["std"] ** 2 + b["std"] ** 2) / 2) if a["count"] and b["count"] else 0
        )
        metrics[metric] = ratio(a["mean"] - b["mean"], denominator) if denominator else None

    bins = [
        ("0", 0, 0),
        ("1-20", 1, 20),
        ("21-50", 21, 50),
        ("51-100", 51, 100),
        ("101-300", 101, 300),
        ("301+", 301, math.inf),
    ]
    activity = []
    for name, low, high in bins:
        members = {u for u in train_users if low <= len(train_pos.get(u, ())) <= high}
        active = members & active_users
        included = members & eligible
        activity.append(
            {
                "train_positive_band": name,
                "train_users": len(members),
                "partition_active_users": len(active),
                "eligible_users": len(included),
                "eligible_fraction_of_train_band": ratio(len(included), len(members)),
                "eligible_fraction_of_active_band": ratio(len(included), len(active)),
                "share_of_eligible": ratio(len(included), len(eligible)),
                "relevant_items": distribution(relevant_sizes[u] for u in included),
                "candidate_pool": distribution(candidate_sizes[u] for u in included),
            }
        )
    report.update(
        {
            "profiles": profiles,
            "standardized_mean_difference_eligible_vs_other_train_positive": metrics,
            "train_positive_activity_bands": activity,
        }
    )
    return report


def cutoff_sensitivity(
    development: pd.DataFrame, threshold: int, k_values: list[int]
) -> list[dict]:
    """Use only the fixed development horizon; no access to test rows or ratings."""
    if development.empty:
        return []
    timestamps = sorted(development["timestamp"])
    end = int(timestamps[-1])
    studies = []
    for nominal in (60, 70, 75, 80, 85):
        target = math.ceil(len(development) * Fraction(nominal, 90))
        cutoff = int(timestamps[target - 1])
        earlier = development[development["timestamp"] <= cutoff]
        later = development[development["timestamp"] > cutoff]
        audit = cohort_audit(earlier, later, earlier, threshold, k_values)
        studies.append(
            {
                "nominal_train_percent_of_original_90_percent_horizon": nominal,
                "train_fraction_of_development": float(Fraction(nominal, 90)),
                "cutoff_utc": pd.to_datetime(cutoff, unit="s", utc=True).isoformat(),
                "cutoff_timestamp": cutoff,
                "target_train_rows": target,
                "tied_rows_at_cutoff": timestamps.count(cutoff),
                "validation_horizon_days": (end - cutoff) / 86400,
                **{
                    key: audit[key]
                    for key in (
                        "train_events",
                        "train_users",
                        "train_positive_users",
                        "train_catalog_items",
                        "partition_events",
                        "partition_users",
                        "cold_users_vs_train",
                        "cold_items_vs_train",
                        "eligible_users",
                        "eligible_fraction_of_partition_users",
                        "eligible_fraction_of_train_positive_users",
                        "eligible_partition_event_fraction",
                        "eligible_relevant_pairs",
                        "relevant_items_per_eligible_user",
                        "candidates_per_eligible_user",
                        "total_candidate_scores",
                        "eligible_users_with_at_least_k_candidates",
                        "standardized_mean_difference_eligible_vs_other_train_positive",
                        "train_positive_activity_bands",
                    )
                },
            }
        )
    return studies


def run_review(root: Path) -> dict:
    ratings, movies, users, manifest = load_verified_data(root)
    dataset_config = json.loads((root / "configs/datasets/ml1m.json").read_text(encoding="utf-8"))
    verify_raw_rows(root / dataset_config["raw_dir"], ratings, movies, users)
    protocol_path = root / "configs/protocols/warm_topk_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        protocol["split"] != "global_temporal"
        or protocol["fractions"] != [0.8, 0.1, 0.1]
        or not protocol["exclude_prior_rated"]
    ):
        raise ValueError("Readiness audit is for the existing proposed 80/10/10 protocol only.")
    train, validation, test, boundaries = global_temporal_split(ratings, protocol["fractions"])
    development = pd.concat([train, validation], ignore_index=True)
    threshold, k_values = protocol["positive_rating_threshold"], protocol["k"]
    exact = [Fraction(str(fraction)) for fraction in protocol["fractions"]]
    local_train, local_val = per_user_development_split(development, exact[0] / sum(exact[:2]))
    global_audit = cohort_audit(train, validation, train, threshold, k_values)
    local_audit = cohort_audit(local_train, local_val, local_train, threshold, k_values)
    alternatives = cutoff_sensitivity(development, threshold, k_values)
    # The fixed test audit is executed once, after all development-only studies.
    test_audit = cohort_audit(train, test, development, threshold, k_values)
    result = {
        "status": "exploratory_pending_human_review",
        "source_archive_sha256": manifest["files"]["ml-1m.zip"]["sha256"],
        "protocol_config_sha256": sha256(protocol_path),
        "protocol_snapshot": protocol,
        "analysis_source_sha256": sha256(Path(__file__)),
        "math_audit_source_sha256": sha256(Path(__file__).with_name("eda_math_audit.py")),
        "fixed_boundaries": boundaries,
        "development_events": len(development),
        "global_validation": global_audit,
        "per_user_development_validation": local_audit,
        "per_user_time_order": {
            "validation_events_strictly_before_latest_train_timestamp": int(
                (local_val["timestamp"] < local_train["timestamp"].max()).sum()
            ),
            "validation_events_equal_latest_train_timestamp": int(
                (local_val["timestamp"] == local_train["timestamp"].max()).sum()
            ),
            "validation_events_sharing_any_train_timestamp": int(
                local_val["timestamp"].isin(local_train["timestamp"]).sum()
            ),
        },
        "development_only_cutoff_sensitivity": alternatives,
        "fixed_test_feasibility_audit_only": test_audit,
    }
    summary_path = root / "reports/d02_ml1m_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    result["eda_summary_sha256"] = sha256(summary_path)
    result["raw_row_verification"] = "pass_all_ratings_movies_and_user_ids"
    result["independent_math_verification"] = verify_math(
        ratings, movies, users, train, summary, result
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.project_root / "reports/d02_protocol_readiness.json"
    report = run_review(args.project_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Aggregate readiness report saved: {output}")


if __name__ == "__main__":
    main()
