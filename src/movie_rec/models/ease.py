"""EASE (Steck, 2019), trained on binary positive histories from D04."""

import json
import math
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Self
from zipfile import BadZipFile

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

from movie_rec.contracts import (
    ContractError,
    ModelArtifactMetadata,
    ModelCapabilities,
    UnknownEntityError,
)
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMapping, IndexMappings, TrainBundle
from movie_rec.data.prepared_io import array_fingerprint, canonical_hash


def _raw_id(value: int) -> int:
    """Normalize before NumPy can promote mixed signed/unsigned IDs to floats."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Raw IDs must be integers")
    value = int(value)
    if not -(2**63) <= value < 2**63:
        raise ValueError("Raw ID outside signed int64 range")
    return value


@dataclass(frozen=True)
class _History:
    mapping: IndexMappings
    positive: csr_matrix
    supported: np.ndarray

    @classmethod
    def snapshot(cls, train: TrainBundle) -> Self:
        matrix = train.positive
        if (
            not isinstance(matrix, csr_matrix)
            or matrix.shape != train.mapping.shape
            or matrix.dtype != np.uint8
            or not matrix.has_canonical_format
            or np.any(matrix.data != 1)
        ):
            raise ContractError("Expected binary uint8 train CSR on the D04 axes")
        # Cast before multiplication: uint8 co-occurrences wrap at 256.
        positive = matrix.astype(np.float64)
        positive.check_format(full_check=True)
        counts = np.bincount(positive.indices, minlength=positive.shape[1])
        if not np.array_equal(counts, train.popularity):
            raise ContractError("Positive history disagrees with train popularity")
        mapping = IndexMappings(
            IndexMapping(train.mapping.users.raw_ids), IndexMapping(train.mapping.items.raw_ids)
        )
        return cls(mapping, positive, counts > 0)

    def fingerprint(self) -> str:
        return array_fingerprint(
            {
                "users": self.mapping.users.raw_ids,
                "items": self.mapping.items.raw_ids,
                "indices": self.positive.indices,
                "indptr": self.positive.indptr,
            }
        )


@dataclass(frozen=True)
class _State:
    metadata: ModelArtifactMetadata
    history: _History
    weights: np.ndarray


def _solve(x: csr_matrix, regularization: float) -> np.ndarray:
    size = x.shape[1]
    gram = (x.T @ x).toarray(order="F")
    diagonal = gram.diagonal().copy()
    adjusted = diagonal + regularization
    if not np.isfinite(adjusted).all() or np.any(adjusted <= diagonal):
        raise ValueError("Regularization cannot be represented on the Gram diagonal")
    np.fill_diagonal(gram, adjusted)
    try:
        factor = cho_factor(gram, lower=True, overwrite_a=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("EASE Cholesky factorization failed") from exc
    del gram
    weights = np.empty((size, size), dtype=np.float64)
    # Solve against blocks of identity columns, never materializing the full inverse.
    block_size = 256
    for start in range(0, size, block_size):
        stop = min(size, start + block_size)
        rows = np.arange(start, stop)
        cols = np.arange(stop - start)
        rhs = np.zeros((size, stop - start), order="F")
        rhs[rows, cols] = 1
        block = cho_solve(factor, rhs, overwrite_b=True, check_finite=False)
        scale = block[rows, cols]
        if np.any(scale <= 0) or not np.isfinite(block).all():
            raise ContractError("Invalid EASE inverse columns")
        # Equation 8: normalize each target by its own inverse diagonal.
        np.divide(block, -scale, out=weights[:, start:stop])
    np.fill_diagonal(weights, 0)
    if not np.isfinite(weights).all():
        raise ContractError("Invalid EASE weights")
    return weights


def read_ease_weights(path: Path, size: int) -> np.memmap:
    """Validate one NPY matrix without allocating another catalog-sized array."""
    try:
        weights = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, EOFError, TypeError, ValueError, OverflowError, BadZipFile) as exc:
        raise ContractError("Invalid EASE checkpoint file") from exc
    if not isinstance(weights, np.memmap):
        if isinstance(weights, np.lib.npyio.NpzFile):
            weights.close()
        raise ContractError("Expected NPY in EASE checkpoint")
    if (
        weights.shape != (size, size)
        or weights.dtype != np.float64
        or weights.offset + weights.nbytes != path.stat().st_size
        or np.any(weights.diagonal() != 0)
        or any(not np.isfinite(weights[i:i + 256]).all() for i in range(0, size, 256))
    ):
        del weights
        raise ContractError("Invalid EASE checkpoint weights")
    return weights


class EASE:
    """Linear item-to-item scorer with a zero diagonal and ridge penalty."""

    model_id = "ease"
    model_version = "1"
    capabilities = ModelCapabilities(False)

    def __init__(self, **params):
        value = params.pop("lambda", 500)
        if params:
            raise TypeError(f"Unknown EASE parameters: {sorted(params)}")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("lambda must be a real number")
        self._regularization = float(value)
        if not math.isfinite(self._regularization) or self._regularization <= 0:
            raise ValueError("lambda must be finite and positive")
        self._state: _State | None = None

    @property
    def regularization(self) -> float:
        return self._regularization

    def _fitted(self) -> _State:
        if self._state is None:
            raise ContractError("EASE must be fitted before use")
        return self._state

    @property
    def model_metadata(self) -> ModelArtifactMetadata:
        return self._fitted().metadata

    def fit(self, train: TrainBundle) -> None:
        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        history = _History.snapshot(train)
        weights = _solve(history.positive, self.regularization)
        self._state = _State(metadata, history, weights)

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> dict[int, float]:
        state = self._fitted()
        history = state.history
        user = int(history.mapping.users.encode(_raw_id(user_id)))
        candidates = tuple(_raw_id(item) for item in candidate_ids)
        targets = history.mapping.items.encode(candidates)
        if user < 0 or np.any(targets < 0):
            raise UnknownEntityError("Unknown EASE user or candidate")
        if not candidates or history.positive.indptr[user] == history.positive.indptr[user + 1]:
            return {}
        scores = (history.positive[user] @ state.weights).ravel()
        if not np.isfinite(scores).all():
            raise ContractError("Non-finite EASE scores")
        return {
            item: float(scores[j])
            for item, j in zip(candidates, targets, strict=True)
            if history.supported[j]
        }

    def save(self, directory: Path) -> None:
        state = self._fitted()
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError("Expected an empty checkpoint directory")
        path = directory / "weights.npy"
        sidecar = directory / "ease.json"
        metadata = directory / "model_metadata.json"
        with ExitStack() as rollback:
            with path.open("xb") as stream:
                rollback.callback(path.unlink, missing_ok=True)
                np.save(stream, state.weights, allow_pickle=False)
            config = {
                "version": self.model_version,
                "params": {"lambda": self.regularization},
                "shape": list(state.weights.shape),
                "dtype": str(state.weights.dtype),
                "input_fingerprint": state.history.fingerprint(),
                "sha256": sha256(path),
            }
            config["checkpoint_hash"] = canonical_hash(config)
            with sidecar.open("x", encoding="utf-8") as stream:
                rollback.callback(sidecar.unlink, missing_ok=True)
                json.dump(config, stream, allow_nan=False, sort_keys=True)
            try:
                state.metadata.save(metadata)
            except FileExistsError:
                raise
            except OSError:
                metadata.unlink(missing_ok=True)
                raise
            rollback.pop_all()

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        metadata = ModelArtifactMetadata.load_for_train(
            directory / "model_metadata.json",
            train,
            model_id=cls.model_id,
            model_version=cls.model_version,
        )
        history = _History.snapshot(train)
        size = history.mapping.shape[1]
        path = directory / "weights.npy"
        try:
            config = json.loads((directory / "ease.json").read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise TypeError("Expected checkpoint configuration object")
            expected_hash = config.pop("checkpoint_hash")
            if expected_hash != canonical_hash(config):
                raise ValueError("Checkpoint configuration checksum mismatch")
            model = cls(**config["params"])
            if (
                "lambda" not in config["params"]
                or config["version"] != cls.model_version
                or config["shape"] != [size, size]
                or config["dtype"] != "float64"
                or config["input_fingerprint"] != history.fingerprint()
                or config["sha256"] != sha256(path)
            ):
                raise ValueError("Checkpoint metadata mismatch")
            weights = np.array(read_ease_weights(path, size), copy=True)
        except (OSError, EOFError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ContractError("Invalid EASE checkpoint") from exc
        model._state = _State(metadata, history, weights)
        return model
