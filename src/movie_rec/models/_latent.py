"""Shared BPR training, scoring and checkpointing for BPR-MF and LightGCN."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Self

import numpy as np

from movie_rec.contracts import ContractError, ModelArtifactMetadata, ModelCapabilities
from movie_rec.data.negative_sampling import NegativeSampler
from movie_rec.data.preparation import IndexMappings, TrainBundle


def bpr_loss(user, positive, negative, user0, positive0, negative0, reg):
    """Mean -log sigmoid(s_ui - s_uj) plus L2 on the batch's base embeddings."""
    from torch.nn.functional import logsigmoid

    difference = (user * positive).sum(1) - (user * negative).sum(1)
    penalty = (user0.square() + positive0.square() + negative0.square()).sum(1).mean() / 2
    return -logsigmoid(difference).mean() + reg * penalty


def sample_epoch(train: TrainBundle, sampler: NegativeSampler) -> np.ndarray:
    """One uniform unseen negative per train positive; rows are (user, positive, negative)."""
    matrix = train.positive
    rows = []
    for user in np.flatnonzero(np.diff(matrix.indptr)):
        positives = matrix.indices[matrix.indptr[user] : matrix.indptr[user + 1]]
        # The pool depends only on the user, so one call covers all of their positives.
        negatives = sampler.sample_for_pair(int(user), int(positives[0]), count=len(positives))
        if len(negatives):  # Empty when the user has rated the whole catalog.
            rows.append(np.column_stack((np.full(len(positives), user), positives, negatives)))
    return np.concatenate(rows).astype(np.int64) if rows else np.empty((0, 3), dtype=np.int64)


@dataclass(frozen=True)
class _FittedState:
    metadata: ModelArtifactMetadata
    mapping: IndexMappings
    users: np.ndarray
    items: np.ndarray
    trained_users: np.ndarray
    trained_items: np.ndarray


class LatentModel:
    """Subclasses set the IDs and override _propagate; score is a dot product."""

    model_id = ""
    model_version = "1"

    def __init__(
        self, embedding_dim=64, lr=0.001, reg=0.0001, epochs=20, batch_size=2048, seed=42,
        device="cpu",
    ) -> None:
        if min(embedding_dim, epochs, batch_size) < 1 or lr <= 0 or reg < 0:
            raise ValueError("Invalid training hyperparameters.")
        self.embedding_dim, self.lr, self.reg = embedding_dim, lr, reg
        self.epochs, self.batch_size, self.seed, self.device = epochs, batch_size, seed, device
        self.loss_history: list[float] = []
        self._state: _FittedState | None = None

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(supports_zero_positive_items=False)

    def _prepare(self, train: TrainBundle) -> None:
        """Build train-only structures needed by _propagate."""

    def _propagate(self, embeddings):
        return embeddings

    def fit(self, train: TrainBundle) -> None:
        import torch

        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        users, items = train.mapping.shape
        generator = torch.Generator().manual_seed(self.seed)
        initial = torch.randn(users + items, self.embedding_dim, generator=generator) * 0.1
        base = torch.nn.Parameter(initial.to(self.device))
        optimizer = torch.optim.Adam([base], lr=self.lr)
        sampler = NegativeSampler(train, self.seed)
        order = np.random.default_rng(self.seed + 1)
        self._prepare(train)
        self.loss_history = []
        for _ in range(self.epochs):
            samples = sample_epoch(train, sampler)
            if not len(samples):
                raise ContractError("No trainable positive pairs.")
            samples = torch.from_numpy(samples[order.permutation(len(samples))]).to(self.device)
            total = 0.0
            for batch in samples.split(self.batch_size):
                u, i, j = batch[:, 0], batch[:, 1] + users, batch[:, 2] + users
                final = self._propagate(base)
                loss = bpr_loss(final[u], final[i], final[j], base[u], base[i], base[j], self.reg)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.loss_history.append(total / len(samples))
        with torch.no_grad():
            final = self._propagate(base).cpu().numpy()
        if not np.isfinite(final).all():
            raise ContractError("Training diverged: non-finite embeddings.")
        self._state = _FittedState(
            metadata, train.mapping, final[:users].copy(), final[users:].copy(),
            train.activity["user_positive_count"] > 0, train.popularity > 0,
        )

    def _require_fitted(self) -> _FittedState:
        if self._state is None:
            raise ContractError(f"{self.model_id} must be fitted before use.")
        return self._state

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> dict[int, float]:
        state = self._require_fitted()
        if isinstance(user_id, bool) or not isinstance(user_id, Integral):
            raise TypeError("Raw user ID must be an integer.")
        user = int(state.mapping.users.encode(int(user_id)))
        if user < 0 or not state.trained_users[user] or not len(candidate_ids):
            return {}
        indices = state.mapping.items.encode(list(candidate_ids))
        indices = indices[indices >= 0]
        indices = indices[state.trained_items[indices]]  # Omit never-trained embeddings.
        scores = state.items[indices].astype(np.float64) @ state.users[user].astype(np.float64)
        return dict(zip(state.mapping.items.decode(indices).tolist(), scores.tolist(), strict=True))

    def save(self, directory: Path) -> None:
        state = self._require_fitted()
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError("A new or empty artifact directory is required.")
        with (directory / f"{self.model_id}_state.npz").open("xb") as stream:
            np.savez_compressed(stream, users=state.users, items=state.items)
        state.metadata.save(directory / "model_metadata.json")

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        metadata = ModelArtifactMetadata.load_for_train(
            directory / "model_metadata.json", train,
            model_id=cls.model_id, model_version=cls.model_version,
        )
        try:
            with np.load(directory / f"{cls.model_id}_state.npz", allow_pickle=False) as archive:
                users, items = archive["users"], archive["items"]
        except (OSError, ValueError, KeyError) as exc:
            raise ContractError(f"Cannot read {cls.model_id} state: {exc}") from exc
        if (
            (len(users), len(items)) != train.mapping.shape
            or users.shape[1:] != items.shape[1:]
            or not (np.isfinite(users).all() and np.isfinite(items).all())
        ):
            raise ContractError("Checkpoint embeddings do not match the train bundle.")
        model = cls(embedding_dim=users.shape[1])
        model._state = _FittedState(
            metadata, train.mapping, users, items,
            train.activity["user_positive_count"] > 0, train.popularity > 0,
        )
        return model
