"""Most Popular baseline using shared train-only positive interaction counts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Self

from movie_rec.contracts import ContractError, ModelArtifactMetadata, ModelCapabilities

if TYPE_CHECKING:
    from movie_rec.data.preparation import TrainBundle


class MostPopular:
    """Score any known candidate by its global positive count, including zero."""

    model_id = "pop"
    model_version = "1"

    def __init__(self) -> None:
        self._metadata: ModelArtifactMetadata | None = None
        self._counts: dict[int, int] = {}

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(supports_zero_positive_items=True)

    @property
    def model_metadata(self) -> ModelArtifactMetadata | None:
        return self._metadata

    def fit(self, train: TrainBundle) -> None:
        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        counts = train.popularity
        users, items = train.mapping.shape
        if (
            counts.shape != (items,)
            or counts.dtype.name != "int64"
            or (counts < 0).any()
            or (counts > users).any()
        ):
            raise ContractError("Invalid train popularity counts.")
        self._counts = dict(zip(train.catalog_ids, counts.tolist(), strict=True))
        self._metadata = metadata

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> dict[int, float]:
        if self._metadata is None:
            raise ContractError("Most Popular must be fitted before scoring.")
        if isinstance(user_id, bool) or not isinstance(user_id, Integral):
            raise TypeError("Raw user ID must be an integer.")
        scores = {}
        for candidate in candidate_ids:
            if isinstance(candidate, bool) or not isinstance(candidate, Integral):
                raise TypeError("Raw candidate IDs must be integers.")
            item_id = int(candidate)
            if item_id in self._counts:
                scores[item_id] = float(self._counts[item_id])
        return scores

    def save(self, directory: Path) -> None:
        if self._metadata is None:
            raise ContractError("Most Popular must be fitted before saving.")
        directory.mkdir(parents=True, exist_ok=True)
        state_path = directory / "pop_counts.json"
        metadata_path = directory / "model_metadata.json"
        if state_path.exists() or metadata_path.exists():
            raise FileExistsError("Most Popular artifact already exists.")
        with state_path.open("x", encoding="utf-8") as stream:
            json.dump(self._counts, stream, separators=(",", ":"))
            stream.write("\n")
        self._metadata.save(metadata_path)

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        metadata = ModelArtifactMetadata.load_for_train(
            directory / "model_metadata.json",
            train,
            model_id=cls.model_id,
            model_version=cls.model_version,
        )
        try:
            state = json.loads((directory / "pop_counts.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContractError(f"Cannot read Most Popular state: {exc}") from exc

        model = cls()
        model.fit(train)
        expected = {str(item): count for item, count in model._counts.items()}
        if (
            not isinstance(state, dict)
            or any(type(count) is not int for count in state.values())
            or state != expected
        ):
            raise ContractError("Most Popular state disagrees with verified train popularity.")
        model._counts = {int(item): count for item, count in state.items()}
        model._metadata = metadata
        return model
