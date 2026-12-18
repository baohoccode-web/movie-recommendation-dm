"""Minimal stable score boundary; data bundle evolves after EDA review."""
from collections.abc import Mapping, Sequence
from typing import Protocol


class Scorer(Protocol):
    """Score raw IDs, not internal contiguous indices."""

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> Mapping[int, float]:
        """Return finite scores for candidate items; omit unavailable scores."""
        ...
