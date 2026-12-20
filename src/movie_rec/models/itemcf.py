"""Train-only binary item cosine with co-occurrence shrinkage and source-row pruning."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path
from typing import Self
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix

from movie_rec.contracts import ContractError, ModelArtifactMetadata, ModelCapabilities
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMappings, TrainBundle
from movie_rec.data.prepared_io import array_fingerprint, canonical_hash


@dataclass(frozen=True)
class _FittedState:
    metadata: ModelArtifactMetadata
    mapping: IndexMappings
    history: csr_matrix
    similarity: csr_matrix


def _training_history(train: TrainBundle) -> tuple[csr_matrix, np.ndarray]:
    """Validate the binary input and take an independent snapshot of positive history."""
    users, items = train.mapping.shape
    if max(users, items) > np.iinfo(np.int32).max:
        raise ContractError("ItemCF requires train axes representable by int32.")
    matrix = train.positive
    if (
        not isinstance(matrix, csr_matrix)
        or matrix.shape != (users, items)
        or matrix.dtype != np.uint8
        or not matrix.has_canonical_format
        or np.any(matrix.data != 1)
    ):
        raise ContractError("ItemCF requires canonical binary uint8 train positives.")
    history = matrix.copy()
    history.check_format(full_check=True)
    counts = np.bincount(history.indices, minlength=items)
    popularity = train.popularity
    if popularity.dtype != np.int64 or not np.array_equal(counts, popularity):
        raise ContractError("ItemCF train positive counts disagree with item mapping.")
    return history, counts


def _input_fingerprint(mapping: IndexMappings, history: csr_matrix) -> str:
    """Bind the checkpoint to the actual axes and positive histories used by the adapter."""
    return array_fingerprint(
        {
            "user_ids": mapping.users.raw_ids,
            "item_ids": mapping.items.raw_ids,
            "positive_indices": history.indices,
            "positive_indptr": history.indptr,
        }
    )


class ItemCF:
    """Accumulate retained outgoing neighbor weights from each liked train item."""

    model_id = "itemcf"
    model_version = "2"

    def __init__(
        self, neighborhood_size: int = 50, shrinkage: float = 10.0, *, block_size: int = 256
    ) -> None:
        for name, value in (("neighborhood_size", neighborhood_size), ("block_size", block_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(shrinkage, bool) or not isinstance(shrinkage, Real):
            raise TypeError("shrinkage must be a finite nonnegative number.")
        try:
            numeric_shrinkage = float(shrinkage)
        except OverflowError as exc:
            raise ValueError("shrinkage must be a finite nonnegative number.") from exc
        if not math.isfinite(numeric_shrinkage) or numeric_shrinkage < 0:
            raise ValueError("shrinkage must be a finite nonnegative number.")
        self._neighborhood_size = int(neighborhood_size)
        self._shrinkage = numeric_shrinkage
        self._block_size = int(block_size)
        self._state: _FittedState | None = None

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(supports_zero_positive_items=False)

    @property
    def neighborhood_size(self) -> int:
        return self._neighborhood_size

    @property
    def shrinkage(self) -> float:
        return self._shrinkage

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def similarity(self) -> csr_matrix:
        """Return a copy of the fitted source-row CSR matrix for inspection."""
        return self._require_fitted().similarity.copy()

    def _require_fitted(self) -> _FittedState:
        if self._state is None:
            raise ContractError("ItemCF must be fitted before use.")
        return self._state

    def fit(self, train: TrainBundle) -> None:
        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        history, counts = _training_history(train)
        similarity = self._build_similarity(history, counts)
        self._state = _FittedState(metadata, train.mapping, history, similarity)

    def _build_similarity(self, history: csr_matrix, counts: np.ndarray) -> csr_matrix:
        # A co-count is bounded by the number of users, validated before this cast.
        x_safe = history.astype(np.int32)
        columns = x_safe.tocsc()
        items = history.shape[1]
        counts = counts.astype(np.float64)
        shrink_num, shrink_den = self.shrinkage.as_integer_ratio()
        data_parts, index_parts = [], []
        indptr = np.zeros(items + 1, dtype=np.int64)
        for start in range(0, items, self.block_size):
            stop = min(start + self.block_size, items)
            block = (columns[:, start:stop].T @ x_safe).tocsr()
            for local_row, source in enumerate(range(start, stop)):
                begin, end = block.indptr[local_row : local_row + 2]
                targets = block.indices[begin:end]
                co = block.data[begin:end]
                valid = (targets != source) & (co > 0) & (counts[targets] > 0)
                targets = targets[valid]
                co = co[valid].astype(np.float64)
                if targets.size:
                    weights = co / np.sqrt(counts[source] * counts[targets])
                    weights *= co / (co + self.shrinkage)
                    # Mapping indices are sorted by raw ID. Use float64 for the
                    # fast ordering, then resolve numerical ambiguity at the cutoff.
                    order = np.lexsort((targets, -weights))
                    limit = min(self.neighborhood_size, len(order))
                    if limit < len(order):
                        cutoff = weights[order[limit - 1]]
                        # The weight uses a product, sqrt, two divisions and a
                        # multiplication. A few float64 ulps can split an exact tie.
                        # This window only selects contenders for exact comparison.
                        tolerance = 8 * np.finfo(np.float64).eps * cutoff
                        if cutoff - weights[order[limit]] <= tolerance:
                            near = np.flatnonzero(np.abs(weights[order] - cutoff) <= tolerance)
                            first, last = int(near[0]), int(near[-1]) + 1
                            exact_order = []
                            for index in order[first:last]:
                                c = int(co[index])
                                # Squared weight, omitting the common source
                                # support and shrink_den**2 factors.
                                squared = Fraction(
                                    c**4,
                                    int(counts[targets[index]]) * (c * shrink_den + shrink_num)**2,
                                )
                                exact_order.append((-squared, int(targets[index]), index))
                            order[first:last] = [index for _, _, index in sorted(exact_order)]
                    selected = order[:limit]
                    selected = selected[np.argsort(targets[selected])]
                    stored = weights[selected].astype(np.float32)
                    if not np.isfinite(stored).all() or np.any(stored <= 0):
                        raise ContractError("ItemCF weights are not representable as positive float32.")
                    data_parts.append(stored)
                    index_parts.append(targets[selected])
                    indptr[source + 1] = len(stored)
            # Only one block of integer co-occurrences is retained at a time.
            del block
        np.cumsum(indptr, out=indptr)
        if indptr[-1] > np.iinfo(np.int32).max:
            raise ContractError("ItemCF pruned matrix exceeds int32 CSR capacity.")
        data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float32)
        indices = np.concatenate(index_parts) if index_parts else np.empty(0, dtype=np.int32)
        return csr_matrix(
            (data, indices.astype(np.int32, copy=False), indptr.astype(np.int32)),
            shape=(items, items),
        )

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> dict[int, float]:
        state = self._require_fitted()
        if isinstance(user_id, bool) or not isinstance(user_id, Integral):
            raise TypeError("Raw user ID must be an integer.")
        candidates = tuple(candidate_ids)
        if any(isinstance(item, bool) or not isinstance(item, Integral) for item in candidates):
            raise TypeError("Raw candidate IDs must be integers.")
        user = int(state.mapping.users.encode(int(user_id)))
        indices = state.mapping.items.encode([int(item) for item in candidates])
        if user < 0 or not candidates:
            return {}
        candidate_by_index = {
            int(index): int(item)
            for index, item in zip(indices, candidates, strict=True)
            if index >= 0
        }
        scores: dict[int, float] = {}
        history, matrix = state.history, state.similarity
        begin, end = history.indptr[user : user + 2]
        for source in history.indices[begin:end]:
            left, right = matrix.indptr[source : source + 2]
            for target, weight in zip(matrix.indices[left:right], matrix.data[left:right], strict=True):
                item_id = candidate_by_index.get(int(target))
                if item_id is not None:
                    scores[item_id] = scores.get(item_id, 0.0) + float(weight)
        return scores

    def save(self, directory: Path) -> None:
        state = self._require_fitted()
        if directory.is_symlink() or (
            directory.exists() and (not directory.is_dir() or any(directory.iterdir()))
        ):
            raise FileExistsError("ItemCF requires a new or empty artifact directory.")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".itemcf-", dir=directory.parent) as temporary:
            stage = Path(temporary) / "checkpoint"
            stage.mkdir()
            matrix = state.similarity
            matrix_path = stage / "similarity.npz"
            np.savez_compressed(
                matrix_path, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
                shape=np.asarray(matrix.shape, dtype=np.int64),
            )
            metadata_path = stage / "model_metadata.json"
            state.metadata.save(metadata_path)
            params = {
                "format_version": "1",
                "orientation": "source-row",
                "neighborhood_size": self.neighborhood_size,
                "shrinkage": self.shrinkage,
                "block_size": self.block_size,
                "input_fingerprint": _input_fingerprint(state.mapping, state.history),
                "matrix_sha256": sha256(matrix_path),
                "metadata_sha256": sha256(metadata_path),
            }
            params["manifest_fingerprint"] = canonical_hash(params)
            (stage / "parameters.json").write_text(
                json.dumps(params, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
            )
            # D04 callers may create an empty checkpoint directory before save.
            # Exclusive file creation prevents overwrite, and the manifest is published
            # last so an interrupted save cannot be loaded as a completed checkpoint.
            directory.mkdir(exist_ok=True)
            if directory.is_symlink() or any(directory.iterdir()):
                raise FileExistsError("ItemCF requires a new or empty artifact directory.")
            for name in ("similarity.npz", "model_metadata.json", "parameters.json"):
                with (stage / name).open("rb") as source, (directory / name).open("xb") as dest:
                    shutil.copyfileobj(source, dest)

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        metadata_path = directory / "model_metadata.json"
        metadata = ModelArtifactMetadata.load_for_train(
            metadata_path, train, model_id=cls.model_id, model_version=cls.model_version
        )
        matrix_path = directory / "similarity.npz"
        try:
            params = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
            fingerprint = params.pop("manifest_fingerprint")
            if (
                fingerprint != canonical_hash(params)
                or params.pop("format_version") != "1"
                or params.pop("orientation") != "source-row"
                or params.pop("matrix_sha256") != sha256(matrix_path)
                or params.pop("metadata_sha256") != sha256(metadata_path)
            ):
                raise ValueError("ItemCF artifact checksum or format mismatch.")
            input_fingerprint = params.pop("input_fingerprint")
            if set(params) != {"neighborhood_size", "shrinkage", "block_size"}:
                raise ValueError("Unexpected ItemCF parameters.")
            model = cls(**params)
            with np.load(matrix_path, allow_pickle=False) as archive:
                if sorted(archive.files) != ["data", "indices", "indptr", "shape"]:
                    raise ValueError("Unexpected ItemCF matrix arrays.")
                arrays = {name: archive[name] for name in archive.files}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, BadZipFile, EOFError) as exc:
            raise ContractError(f"Cannot read ItemCF artifact: {exc}") from exc

        history, counts = _training_history(train)
        if input_fingerprint != _input_fingerprint(train.mapping, history):
            raise ContractError("ItemCF checkpoint mapping or positive history mismatch.")
        matrix = model._restore_similarity(arrays, counts)
        model._state = _FittedState(metadata, train.mapping, history, matrix)
        return model

    def _restore_similarity(self, arrays: dict[str, np.ndarray], counts: np.ndarray) -> csr_matrix:
        items = len(counts)
        data, indices, indptr, shape = (arrays[k] for k in ("data", "indices", "indptr", "shape"))
        # Validate raw buffers before SciPy can coerce index dtypes or truncate extra entries.
        if (
            shape.dtype != np.int64 or not np.array_equal(shape, [items, items])
            or data.dtype != np.float32 or indices.dtype != np.int32 or indptr.dtype != np.int32
            or data.ndim != 1 or indices.shape != data.shape or indptr.shape != (items + 1,)
            or indptr[0] != 0 or indptr[-1] != len(data) or np.any(indptr[1:] < indptr[:-1])
            or np.any(indices < 0) or np.any(indices >= items)
            or not np.isfinite(data).all() or np.any(data <= 0) or np.any(data > 1)
        ):
            raise ContractError("Invalid ItemCF CSR shape, dtype, pointers, indices or weights.")
        degrees = np.diff(indptr)
        matrix = csr_matrix((data, indices, indptr), shape=(items, items))
        if (
            not matrix.has_canonical_format
            or np.any(matrix.diagonal() != 0)
            or np.any(degrees > self.neighborhood_size)
            or np.any(degrees[counts == 0])
            or np.any(counts[indices] == 0)
        ):
            raise ContractError("ItemCF CSR violates neighborhood, diagonal or evidence constraints.")
        return matrix
