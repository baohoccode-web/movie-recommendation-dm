"""Genre cosine scoring using the shared positive train user profiles."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Self

import numpy as np

from movie_rec.contracts import ContractError, ModelArtifactMetadata, ModelCapabilities
from movie_rec.data.preparation import GENRE_LABELS, IndexMappings, TrainBundle


@dataclass(frozen=True)
class _FittedState:
    metadata: ModelArtifactMetadata
    mapping: IndexMappings
    items: np.ndarray
    profiles: np.ndarray


def _validate_features(values: np.ndarray, rows: int, name: str) -> None:
    if (
        values.shape != (rows, len(GENRE_LABELS))
        or values.dtype.kind not in "uif"
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ContractError(f"Invalid Content genre features: {name}.")


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    normalized = values.astype(np.float64, copy=True)
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    np.divide(normalized, norms, out=normalized, where=norms > 0)
    return normalized


class ContentBased:
    """Compare existing item genres with each user's mean positive genre vector."""

    model_id = "content"
    model_version = "1"

    def __init__(self, features: Sequence[str] = ("genres",)) -> None:
        if not isinstance(features, (list, tuple)) or tuple(features) != ("genres",):
            raise ValueError("Content supports only features=['genres'].")
        self._features = tuple(features)
        self._state: _FittedState | None = None

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(supports_zero_positive_items=True)

    def _require_fitted(self) -> _FittedState:
        if self._state is None:
            raise ContractError("Content must be fitted before use.")
        return self._state

    def fit(self, train: TrainBundle) -> None:
        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        users, items = train.mapping.shape
        _validate_features(train.item_genres, items, "item_genres")
        _validate_features(train.user_genre_profiles, users, "user_genre_profiles")
        self._state = _FittedState(
            metadata,
            train.mapping,
            _normalize_rows(train.item_genres),
            _normalize_rows(train.user_genre_profiles),
        )

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> dict[int, float]:
        state = self._require_fitted()
        if isinstance(user_id, bool) or not isinstance(user_id, Integral):
            raise TypeError("Raw user ID must be an integer.")
        candidates = tuple(candidate_ids)
        if any(isinstance(item, bool) or not isinstance(item, Integral) for item in candidates):
            raise TypeError("Raw candidate IDs must be integers.")

        user = int(state.mapping.users.encode(int(user_id)))
        if user < 0 or not candidates or not state.profiles[user].any():
            return {}

        indices = state.mapping.items.encode([int(item) for item in candidates])
        indices = indices[indices >= 0]
        # A zero genre vector has undefined cosine; a disjoint nonzero vector scores zero.
        indices = indices[state.items[indices].any(axis=1)]
        scores = np.clip(state.items[indices] @ state.profiles[user], 0.0, 1.0)
        return dict(zip(state.mapping.items.decode(indices).tolist(), scores.tolist(), strict=True))

    def save(self, directory: Path) -> None:
        state = self._require_fitted()
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError("Content requires a new or empty artifact directory.")
        with (directory / "content_state.npz").open("xb") as stream:
            np.savez_compressed(
                stream, features=self._features, items=state.items, profiles=state.profiles
            )
        state.metadata.save(directory / "model_metadata.json")

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        metadata = ModelArtifactMetadata.load_for_train(
            directory / "model_metadata.json",
            train,
            model_id=cls.model_id,
            model_version=cls.model_version,
        )
        try:
            with np.load(directory / "content_state.npz", allow_pickle=False) as archive:
                model = cls(features=archive["features"].tolist())
                items = archive["items"]
                profiles = archive["profiles"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ContractError(f"Cannot read Content state: {exc}") from exc

        user_count, item_count = train.mapping.shape
        _validate_features(items, item_count, "items")
        _validate_features(profiles, user_count, "profiles")
        model._state = _FittedState(metadata, train.mapping, items, profiles)
        return model
