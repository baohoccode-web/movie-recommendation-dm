"""Full-ranking evaluation for a fitted D04 scorer."""

import json
from contextvars import ContextVar
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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

# Only the verified runner scopes this permission to a single scoring call.
_test_scope: ContextVar[tuple | None] = ContextVar("e01_test_scope", default=None)


def _saved_metadata(train: TrainBundle, scorer: Scorer) -> ModelArtifactMetadata:
    """A D04 adapter can expose its fit provenance solely through save()."""
    save = getattr(scorer, "save", None)
    if not callable(save):
        raise ContractError("Missing model metadata and D04 save method")
    with TemporaryDirectory(prefix="e01-") as tmp:
        directory = Path(tmp)
        save(directory)
        path = directory / "model_metadata.json"
        try:
            identity = json.loads(path.read_text(encoding="utf-8"))
            model_id, version = identity["model_id"], identity["model_version"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ContractError("Missing or invalid D04 model metadata") from exc
        return ModelArtifactMetadata.load_for_train(
            path, train, model_id=model_id, model_version=version
        )


def evaluate(
    train: TrainBundle,
    evaluation: EvaluationBundle,
    scorer: Scorer,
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
    scorer: Scorer,
    *,
    checkpoint_metadata: ModelArtifactMetadata | None = None,
    ks: tuple[int, ...] = (5, 10, 20),
    novelty_alpha: float = 1.0,
) -> dict:
    if evaluation.name == "test":
        scope = _test_scope.get()
        if scope is None or not (
            scope[0] is train
            and scope[1] is evaluation
            and scope[2] is scorer
            and scope[3] is checkpoint_metadata
            and scope[4] == ks
        ):
            raise ContractError("Test requires a verified frozen run")
        _test_scope.set(None)
    require_compatible_bundles(train, evaluation)
    metadata = getattr(scorer, "model_metadata", None)
    if metadata is None:
        metadata = checkpoint_metadata or _saved_metadata(train, scorer)
    if not isinstance(metadata, ModelArtifactMetadata):
        raise ContractError("Invalid model metadata")
    expected = ModelArtifactMetadata.from_train(
        getattr(scorer, "model_id", metadata.model_id),
        getattr(scorer, "model_version", metadata.model_version),
        train,
    )
    if metadata != expected or (
        checkpoint_metadata is not None and checkpoint_metadata != expected
    ):
        raise ContractError("Model metadata incompatible with training fingerprint")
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
    report = {
        "protocol_id": evaluation.protocol_id,
        "processed_fingerprint": evaluation.processed_fingerprint,
        "partition": evaluation.name,
        "cohort": evaluation.statistics,
        "recommendation_seconds": recommendation_seconds,
        "novelty_alpha": novelty_alpha,
        "by_k": {int(k): aggregate_at_k(results, evaluation, k, information_bits=bits) for k in ks},
    }
    if metadata.model_id == "fpgrowth":
        # Aggregation has checked the complete, nonempty cohort. Use full candidate counts.
        no_rule = sum(result.supported_candidate_count == 0 for result in results)
        report["model_diagnostics"] = {
            "no_rule_user_count": no_rule,
            "users_evaluated": len(results),
            "no_rule_rate": no_rule / len(results),
        }
    return report
