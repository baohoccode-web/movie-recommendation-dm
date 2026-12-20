"""Aggregate each cutoff separately, with one contribution per eligible user."""

from dataclasses import replace
from statistics import fmean

from movie_rec.data.preparation import EvaluationBundle
from movie_rec.evaluation.metrics import ranking_metrics, validate_k
from movie_rec.evaluation.recommendation import RecommendationResult, summarize_fallback


def aggregate_at_k(
    results: list[RecommendationResult],
    evaluation: EvaluationBundle,
    k: int,
    *,
    information_bits: dict[int, float] | None = None,
) -> dict:
    validate_k(k)
    prefixes = []
    per_user = {}
    for result in results:
        if result.k < k:
            raise ValueError("requested cutoff exceeds scored depth")
        model = result.model_items[:k]
        prefix = replace(
            result, k=k, model_items=model, fallback_items=result.fallback_items[: k - len(model)]
        )
        prefixes.append(prefix)
        per_user[result.user_id] = ranking_metrics(
            prefix.item_ids,
            evaluation.relevant_ids(result.user_id),
            k,
            information_bits=information_bits,
        )
    diagnostics = summarize_fallback(prefixes, evaluation)
    if not per_user or diagnostics["users_evaluated"] != diagnostics["eligible_users"]:
        raise ValueError("expected a complete nonempty eligible cohort")
    macro = {
        name: fmean(row[name] for row in per_user.values())
        for name in next(iter(per_user.values()))
    }
    return {"macro": macro, "diagnostics": diagnostics, "per_user": per_user}
