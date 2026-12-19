"""Common train-only negative sampling for latent and graph models."""

import operator
from typing import TYPE_CHECKING

import numpy as np

from movie_rec.contracts import ContractError

if TYPE_CHECKING:
    from movie_rec.data.preparation import TrainBundle


class NegativeSampler:
    """Sample uniform unseen train items using sparse row indices and a private RNG.

    All indices at this internal training boundary are contiguous train indices.
    Recreate with the same seed and call order for reproducible samples.
    """

    def __init__(self, train: "TrainBundle", seed: int) -> None:
        self._train = train
        self._rng = np.random.default_rng(seed)

    def sample_for_pair(
        self, user_index: int, positive_item_index: int, count: int = 1, *, replace: bool = True
    ) -> np.ndarray:
        """Return int64 negatives; an empty pool returns an empty array to skip/report."""
        if any(
            isinstance(value, (bool, np.bool_))
            for value in (user_index, positive_item_index, count)
        ):
            raise TypeError("Negative sampler indices and count must be integers.")
        user = operator.index(user_index)
        item = operator.index(positive_item_index)
        count = operator.index(count)
        users, items = self._train.mapping.shape
        if not 0 <= user < users or not 0 <= item < items:
            raise IndexError("Negative sampler expects known internal train indices.")
        if not self._train.positive[user, item]:
            raise ContractError(
                "Pair is not a train positive; zero-positive users have no sampling pair."
            )
        if count < 0:
            raise ValueError("Negative sample count must be nonnegative.")
        observed = self._train.observed
        start, end = observed.indptr[user : user + 2]
        seen = observed.indices[start:end]
        pool_size = items - len(seen)
        if pool_size == 0 or count == 0:
            return np.empty(0, dtype=np.int64)
        if not replace and count > pool_size:
            raise ValueError("Requested more distinct negatives than available in the train pool.")
        ranks = self._rng.choice(pool_size, size=count, replace=replace)
        # The kth unseen item is k plus the number of observed indices before it.
        # Subtract each seen index's offset to find that count by binary search.
        shifted = seen.astype(np.int64, copy=False) - np.arange(len(seen), dtype=np.int64)
        return (ranks + np.searchsorted(shifted, ranks, side="right")).astype(np.int64, copy=False)
