"""Binary relevance metrics for one eligible user."""

from collections.abc import Mapping, Sequence
from math import fsum, isfinite, log2
from numbers import Integral


def validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer")


def ranking_metrics(
    ranked: Sequence[int],
    relevant: Sequence[int] | set[int],
    k: int,
    *,
    information_bits: Mapping[int, float] | None = None,
) -> dict[str, float]:
    """Compute one prefix. Empty relevance must be excluded by the cohort builder."""
    validate_k(k)
    truth = set(relevant)
    if not truth:
        raise ValueError("empty relevance outside eligible cohort")
    top = ranked[:k]
    if len(set(top)) != len(top):
        raise ValueError("duplicate recommendation")
    gains = [1 / log2(i + 2) for i in range(min(k, len(truth)))]
    hits = [i for i, item in enumerate(top) if item in truth]
    metrics = {
        "precision": len(hits) / k,
        "recall": len(hits) / len(truth),
        "ndcg": fsum(1 / log2(i + 2) for i in hits) / fsum(gains),
    }
    if information_bits is not None:
        if not top:
            raise ValueError("novelty requires at least one recommendation")
        metrics["novelty"] = fsum(information_bits[item] for item in top) / len(top)
        if not isfinite(metrics["novelty"]):
            raise ValueError("non-finite novelty")
    return metrics
