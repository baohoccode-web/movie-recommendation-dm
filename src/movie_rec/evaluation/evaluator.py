"""Full-ranking evaluation for a fitted D04 scorer."""

from math import log2
from time import perf_counter
from typing import Protocol

from movie_rec.contracts import (
    ContractError,
    ModelArtifactMetadata,
    Scorer,
    require_compatible_bundles,
)
from movie_rec.data.preparation import EvaluationBundle, TrainBundle
from movie_rec.evaluation.aggregation import aggregate_at_k
from movie_rec.evaluation.metrics import validate_k
from movie_rec.evaluation.recommendation import recommend_with_fallback


class FittedScorer(Scorer, Protocol):
    model_id: str
    model_version: str

    @property
    def model_metadata(self) -> ModelArtifactMetadata | None: ...


def evaluate(
    train: TrainBundle,
    evaluation: EvaluationBundle,
    scorer: FittedScorer,
    *,
    ks: tuple[int, ...] = (5, 10, 20),
    novelty_alpha: float = 1.0,
) -> dict:
    """Public scoring is validation only. Use the frozen run path for test."""
    if evaluation.name != "validation":
        raise ValueError("test requires a locked validation run")
    return _evaluate(train, evaluation, scorer, ks=ks, novelty_alpha=novelty_alpha)


def _evaluate(
    train: TrainBundle,
    evaluation: EvaluationBundle,
    scorer: FittedScorer,
    *,
    ks: tuple[int, ...] = (5, 10, 20),
    novelty_alpha: float = 1.0,
) -> dict:
    require_compatible_bundles(train, evaluation)
    metadata = getattr(scorer, "model_metadata", None)
    if not isinstance(
        metadata, ModelArtifactMetadata
    ) or metadata != ModelArtifactMetadata.from_train(scorer.model_id, scorer.model_version, train):
        raise ContractError("Model metadata missing or incompatible with training fingerprint")
    if evaluation.name not in ("validation", "test"):
        raise ValueError("unknown evaluation partition")
    for k in ks:
        validate_k(k)
    if not ks or len(set(ks)) != len(ks):
        raise ValueError("provide distinct cutoffs")
    if isinstance(novelty_alpha, bool) or novelty_alpha != 1:
        raise ValueError("E01 fixes novelty_alpha at 1")
    catalog = evaluation.candidate_catalog_ids
    counts = train.popularity[train.mapping.items.encode(catalog)]
    total = int(counts.sum()) + len(catalog)
    bits = {
        item: log2(total) - log2(int(count) + 1)
        for item, count in zip(catalog, counts, strict=True)
    }

    start = perf_counter()
    results = [
        recommend_with_fallback(train, evaluation, scorer, user, max(ks))
        for user in evaluation.eligible_user_ids
    ]
    recommendation_seconds = perf_counter() - start
    return {
        "protocol_id": evaluation.protocol_id,
        "processed_fingerprint": evaluation.processed_fingerprint,
        "partition": evaluation.name,
        "cohort": evaluation.statistics,
        "recommendation_seconds": recommendation_seconds,
        "novelty_alpha": novelty_alpha,
        "by_k": {int(k): aggregate_at_k(results, evaluation, k, information_bits=bits) for k in ks},
    }
