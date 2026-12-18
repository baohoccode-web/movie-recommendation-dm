"""Shared deterministic ranking helper, independent of any specific model."""
import math
from collections.abc import Iterable, Mapping


def rank_candidates(
    scores: Mapping[int, float],
    candidates: Iterable[int],
    seen: Iterable[int],
    k: int,
) -> list[int]:
    if k <= 0:
        raise ValueError("k must be positive")
    eligible = set(candidates) - set(seen)
    valid = [(item, scores[item]) for item in eligible if item in scores]
    if any(not math.isfinite(value) for _, value in valid):
        raise ValueError("non-finite eligible score")
    return [item for item, _ in sorted(valid, key=lambda pair: (-pair[1], pair[0]))[:k]]
