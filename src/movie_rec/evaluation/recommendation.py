"""Shared candidate-to-recommendation boundary and auditable train-only fallback."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real

from movie_rec.contracts import (
    ContractError,
    ModelCapabilities,
    Scorer,
    UnknownEntityError,
    require_bundle_metadata,
    require_compatible_bundles,
)
from movie_rec.data.preparation import EvaluationBundle, TrainBundle
from movie_rec.evaluation.ranking import rank_candidates


@dataclass(frozen=True)
class RecommendationResult:
    user_id: int
    partition: str
    processed_fingerprint: str
    k: int
    candidate_count: int
    supported_candidate_count: int
    model_items: tuple[int, ...]
    fallback_items: tuple[int, ...]

    @property
    def item_ids(self) -> tuple[int, ...]:
        return self.model_items + self.fallback_items

    @property
    def unsupported_candidate_count(self) -> int:
        return self.candidate_count - self.supported_candidate_count

    @property
    def fallback_count(self) -> int:
        return len(self.fallback_items)


def recommend_with_fallback(
    train: TrainBundle, evaluation: EvaluationBundle, scorer: Scorer, user_id: int, k: int
) -> RecommendationResult:
    """Score the full eligible raw catalog once, then append separately ranked fallback.

    Missing keys are explicit unsupported items. Exceptions, extra keys, invalid
    values and undeclared zero-positive scores are contract errors, never fallback.
    """
    if not isinstance(k, Integral) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    require_compatible_bundles(train, evaluation)
    candidates = evaluation.candidate_ids(user_id)
    if not evaluation.is_eligible(user_id):
        raise ContractError("User is outside the primary warm eligible cohort.")
    return _recommend_candidates(train, scorer, user_id, candidates, k, evaluation.name)


def recommend_from_train(
    train: TrainBundle, scorer: Scorer, user_id: int, k: int
) -> RecommendationResult:
    """Rank unseen train-catalog items for a user with positive train history."""
    if not isinstance(k, Integral) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    require_bundle_metadata(train)
    if not isinstance(user_id, Integral) or isinstance(user_id, bool):
        raise TypeError("Raw user ID must be an integer.")
    index = int(train.mapping.users.encode(user_id))
    if index < 0:
        raise UnknownEntityError("User is absent from the train mapping.")
    if train.activity["user_positive_count"][index] == 0:
        raise ContractError("User has no positive train history.")
    candidates = tuple(train.mapping.items.decode(train.negative_pool(index)).tolist())
    return _recommend_candidates(train, scorer, user_id, candidates, k, "demo_train")


def _recommend_candidates(
    train: TrainBundle,
    scorer: Scorer,
    user_id: int,
    candidates: tuple[int, ...],
    k: int,
    partition: str,
) -> RecommendationResult:
    candidate_set = set(candidates)
    returned = scorer.score(int(user_id), candidates)
    if not isinstance(returned, Mapping):
        raise ContractError("Scorer must return a mapping of raw item IDs to finite scores.")
    scores = {}
    for item_id, value in returned.items():
        if (
            isinstance(item_id, bool)
            or not isinstance(item_id, Integral)
            or item_id not in candidate_set
        ):
            raise ContractError("Scorer returned an invalid or noncandidate raw item ID.")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ContractError("Scorer returned a nonnumeric score.")
        try:
            score = float(value)
        except (OverflowError, ValueError) as exc:
            raise ContractError("Scorer returned an invalid numeric score.") from exc
        if not math.isfinite(score):
            raise ContractError("Scorer returned a non-finite score.")
        scores[int(item_id)] = score

    capabilities = getattr(scorer, "capabilities", ModelCapabilities())
    if not isinstance(capabilities, ModelCapabilities):
        raise ContractError("Invalid model capabilities declaration.")
    if scores and not capabilities.supports_zero_positive_items:
        indices = train.mapping.items.encode(list(scores))
        if (train.popularity[indices] == 0).any():
            raise ContractError("Scorer returned scores for unsupported zero-positive items.")

    supported = tuple(rank_candidates(scores, candidates, (), k))
    fallback = ()
    if len(supported) < k:
        remaining = [item for item in candidates if item not in scores]
        counts = train.popularity[train.mapping.items.encode(remaining)]
        fallback_scores = dict(zip(remaining, counts.tolist(), strict=True))
        fallback = tuple(rank_candidates(fallback_scores, remaining, (), k - len(supported)))
    metadata = require_bundle_metadata(train)
    return RecommendationResult(
        int(user_id),
        partition,
        metadata.processed_fingerprint,
        int(k),
        len(candidates),
        len(scores),
        supported,
        fallback,
    )


def summarize_fallback(
    results: Iterable[RecommendationResult], evaluation: EvaluationBundle
) -> dict:
    """Aggregate diagnostic counts and catalog coverage, without evaluating relevance metrics."""
    metadata = require_bundle_metadata(evaluation)
    catalog = set(evaluation.candidate_catalog_ids)
    eligible = set(evaluation.eligible_user_ids)
    seen_users, model_items, all_items = set(), set(), set()
    fallback_users = fallback_count = model_count = candidate_count = supported_count = 0
    k = None
    for result in results:
        if k is None:
            k = result.k
        if (
            result.processed_fingerprint != metadata.processed_fingerprint
            or result.partition != evaluation.name
            or result.user_id not in eligible
            or result.user_id in seen_users
            or result.k != k
            or result.k <= 0
        ):
            raise ContractError(
                "Recommendation audit mixes cohorts, partitions or bundle fingerprints."
            )
        candidates = set(evaluation.candidate_ids(result.user_id))
        if (
            len(result.item_ids) != len(set(result.item_ids))
            or not set(result.item_ids) <= candidates
            or result.candidate_count != len(candidates)
            or not 0 <= result.supported_candidate_count <= len(candidates)
            or len(result.model_items) != min(result.k, result.supported_candidate_count)
            or len(result.item_ids) != min(result.k, len(candidates))
        ):
            raise ContractError("Recommendation audit result violates candidate or support counts.")
        seen_users.add(result.user_id)
        model_items.update(result.model_items)
        all_items.update(result.item_ids)
        fallback_users += bool(result.fallback_items)
        fallback_count += result.fallback_count
        model_count += len(result.model_items)
        candidate_count += result.candidate_count
        supported_count += result.supported_candidate_count
    users = len(seen_users)
    return {
        "k": k,
        "users_evaluated": users,
        "eligible_users": len(eligible),
        "users_with_fallback": fallback_users,
        "user_fallback_rate": fallback_users / users if users else None,
        "fallback_recommendation_count": fallback_count,
        "model_recommendation_count": model_count,
        "unsupported_candidate_count": candidate_count - supported_count,
        "candidate_count": candidate_count,
        "supported_candidate_count": supported_count,
        "candidate_score_coverage": supported_count / candidate_count if candidate_count else None,
        "catalog_size": len(catalog),
        "distinct_model_recommended_items": len(model_items),
        "catalog_coverage_before_fallback": len(model_items) / len(catalog) if catalog else None,
        "catalog_coverage_after_fallback": len(all_items) / len(catalog) if catalog else None,
    }
