"""Train-only binary user cosine with co-positive shrinkage and query-row pruning."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from io import BytesIO
from numbers import Integral, Real
from pathlib import Path
from typing import Self
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix

from movie_rec.contracts import ContractError, ModelArtifactMetadata, ModelCapabilities
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMapping, IndexMappings, TrainBundle
from movie_rec.data.prepared_io import array_fingerprint, canonical_hash


@dataclass(frozen=True)
class _FittedState:
    metadata: ModelArtifactMetadata
    mapping: IndexMappings
    history: csr_matrix
    similarity: csr_matrix


def _training_history(train: TrainBundle) -> tuple[IndexMappings, csr_matrix, np.ndarray]:
    """Validate and snapshot the D04 axes, binary history and positive counts."""
    if (
        not isinstance(train, TrainBundle) or not isinstance(train.mapping, IndexMappings)
        or not isinstance(train.mapping.users, IndexMapping)
        or not isinstance(train.mapping.items, IndexMapping)
    ):
        raise ContractError("UserCF requires a TrainBundle with D04 mappings.")
    if not isinstance(train.activity, dict):
        raise ContractError("UserCF requires D04 train activity counts.")
    users, items = train.mapping.shape
    capacity = np.iinfo(np.int32).max
    if min(users, items) <= 0 or max(users, items) > capacity:
        raise ContractError("UserCF requires nonempty train axes representable by int32.")
    try:
        mapping = IndexMappings(IndexMapping(train.mapping.users.raw_ids),
                                IndexMapping(train.mapping.items.raw_ids))
    except (TypeError, ValueError) as exc:
        raise ContractError("Invalid UserCF train mapping.") from exc
    matrix = train.positive
    if (
        not isinstance(matrix, csr_matrix) or matrix.shape != (users, items)
        or matrix.dtype != np.uint8 or matrix.data.ndim != 1
        or matrix.indices.shape != matrix.data.shape or matrix.indptr.shape != (users + 1,)
        or matrix.indices.dtype.kind != "i" or matrix.indptr.dtype.kind != "i"
        or matrix.indptr[0] != 0 or matrix.indptr[-1] != len(matrix.data)
        or np.any(matrix.indptr[1:] < matrix.indptr[:-1]) or matrix.nnz > capacity
        or np.any(matrix.indices < 0) or np.any(matrix.indices >= items)
        or np.any(matrix.data != 1)
    ):
        raise ContractError("UserCF requires canonical binary uint8 train positives.")
    history = matrix.copy()
    if not history.has_canonical_format:
        raise ContractError("UserCF requires sorted, unique positive CSR indices.")
    counts = np.diff(history.indptr).astype(np.int64)
    item_counts = np.bincount(history.indices, minlength=items)
    for name, expected in (("user_positive_count", counts), ("item_positive_count", item_counts)):
        actual = train.activity.get(name)
        if (not isinstance(actual, np.ndarray) or actual.dtype != np.int64
                or not np.array_equal(expected, actual)):
            raise ContractError(f"UserCF train {name} disagrees with positive history.")
    return mapping, history, counts


def _input_fingerprint(mapping: IndexMappings, history: csr_matrix) -> str:
    return array_fingerprint({
        "user_ids": mapping.users.raw_ids,
        "item_ids": mapping.items.raw_ids,
        "positive_indices": history.indices,
        "positive_indptr": history.indptr,
    })


class UserCF:
    """Similarity-weighted votes from a fixed neighborhood of positive-history users."""

    model_id = "usercf"
    model_version = "1"

    def __init__(
        self, neighborhood_size: int = 50, shrinkage: float = 10.0, *,
        min_support: int = 1, block_size: int = 256,
    ) -> None:
        for name, value in (
            ("neighborhood_size", neighborhood_size), ("min_support", min_support),
            ("block_size", block_size),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
            # v1 persists these values as decimal JSON integers.
            try:
                str(int(value))
            except ValueError as exc:
                raise ValueError(f"{name} exceeds the JSON integer digit limit.") from exc
        if isinstance(shrinkage, bool) or not isinstance(shrinkage, Real):
            raise TypeError("shrinkage must be a finite nonnegative number.")
        try:
            numeric_shrinkage = float(shrinkage)
        except OverflowError as exc:
            raise ValueError("shrinkage must be a finite nonnegative number.") from exc
        if not math.isfinite(numeric_shrinkage) or shrinkage < 0:
            raise ValueError("shrinkage must be a finite nonnegative number.")
        self._neighborhood_size = int(neighborhood_size)
        self._shrinkage = numeric_shrinkage
        self._min_support = int(min_support)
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
    def min_support(self) -> int:
        return self._min_support

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def similarity(self) -> csr_matrix:
        """Return a copy of the directed query-user-row CSR for inspection."""
        return self._require_fitted().similarity.copy()

    def _require_fitted(self) -> _FittedState:
        if self._state is None:
            raise ContractError("UserCF must be fitted before use.")
        return self._state

    def fit(self, train: TrainBundle) -> None:
        mapping, history, counts = _training_history(train)
        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        similarity = self._build_similarity(history, counts)
        self._state = _FittedState(metadata, mapping, history, similarity)

    def _build_similarity(self, history: csr_matrix, counts: np.ndarray) -> csr_matrix:
        # Binary co-counts are bounded by I, which is validated before casting.
        x_safe = history.astype(np.int32)
        transpose = x_safe.T.tocsr()
        users, items = history.shape
        if self.min_support > items or not history.nnz:
            return csr_matrix((users, users), dtype=np.float32)
        float_counts = counts.astype(np.float64)
        shrink_num, shrink_den = self.shrinkage.as_integer_ratio()
        data_parts, index_parts = [], []
        indptr = np.zeros(users + 1, dtype=np.int64)
        capacity = np.iinfo(np.int32).max
        for start in range(0, users, self.block_size):
            stop = min(start + self.block_size, users)
            block = (x_safe[start:stop] @ transpose).tocsr()
            for local_row, source in enumerate(range(start, stop)):
                begin, end = block.indptr[local_row:local_row + 2]
                targets = block.indices[begin:end]
                co = block.data[begin:end]
                valid = (targets != source) & (co >= self.min_support)
                targets = targets[valid]
                co = co[valid].astype(np.float64)
                indptr[source + 1] = indptr[source]
                if not targets.size:
                    continue
                weights = co / np.sqrt(float_counts[source] * float_counts[targets])
                weights *= co / (co + self.shrinkage)
                if not np.isfinite(weights).all() or np.any(weights <= 0):
                    raise ContractError("UserCF computed invalid positive similarities.")

                # D04 sorted raw user IDs make target index an equivalent tie key.
                order = np.lexsort((targets, -weights))
                limit = min(self.neighborhood_size, len(order))
                if limit < len(order):
                    cutoff = weights[order[limit - 1]]
                    # Following M02, the window identifies ambiguous comparisons;
                    # exact squared weights decide their order without a tie tolerance.
                    window = 8 * np.finfo(np.float64).eps * cutoff
                    if cutoff - weights[order[limit]] <= window:
                        near = np.flatnonzero(np.abs(weights[order] - cutoff) <= window)
                        first, last = int(near[0]), int(near[-1]) + 1
                        exact_order = []
                        for index in order[first:last]:
                            c = int(co[index])
                            squared = Fraction(
                                c**4, int(counts[targets[index]]) * (c * shrink_den + shrink_num)**2,
                            )
                            exact_order.append((-squared, int(targets[index]), index))
                        order[first:last] = [index for _, _, index in sorted(exact_order)]
                selected = order[:limit]
                selected = selected[np.argsort(targets[selected])]
                stored = weights[selected].astype(np.float32)
                if not np.isfinite(stored).all() or np.any(stored <= 0):
                    raise ContractError("UserCF weights are not representable as positive float32.")
                indptr[source + 1] += len(stored)
                if indptr[source + 1] > capacity:
                    raise ContractError("UserCF pruned matrix exceeds int32 CSR capacity.")
                data_parts.append(stored)
                index_parts.append(targets[selected])
            del block
        data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float32)
        indices = np.concatenate(index_parts) if index_parts else np.empty(0, dtype=np.int32)
        return csr_matrix(
            (data, indices.astype(np.int32, copy=False), indptr.astype(np.int32)),
            shape=(users, users),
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
            for index, item in zip(indices, candidates, strict=True) if index >= 0
        }
        scores: dict[int, float] = {}
        history, matrix = state.history, state.similarity
        begin, end = matrix.indptr[user:user + 2]
        # Canonical neighbor order fixes the order of float64 additions.
        for neighbor, weight in zip(matrix.indices[begin:end], matrix.data[begin:end], strict=True):
            left, right = history.indptr[neighbor:neighbor + 2]
            vote = float(weight)
            for item in history.indices[left:right]:
                raw_item = candidate_by_index.get(int(item))
                if raw_item is not None:
                    scores[raw_item] = scores.get(raw_item, 0.0) + vote
        return scores

    def save(self, directory: Path) -> None:
        state = self._require_fitted()
        if directory.is_symlink() or (
            directory.exists() and (not directory.is_dir() or any(directory.iterdir()))
        ):
            raise FileExistsError("UserCF requires a new or empty artifact directory.")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".usercf-", dir=directory.parent) as temporary:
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
                "orientation": "query-user-row",
                "neighborhood_size": self.neighborhood_size,
                "shrinkage": self.shrinkage,
                "min_support": self.min_support,
                "block_size": self.block_size,
                "input_fingerprint": _input_fingerprint(state.mapping, state.history),
                "matrix_sha256": sha256(matrix_path),
                "metadata_sha256": sha256(metadata_path),
            }
            params["manifest_fingerprint"] = canonical_hash(params)
            (stage / "parameters.json").write_text(
                json.dumps(params, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
            )
            # Publish the manifest last. An interrupted publication cannot load
            # and exclusive creation prevents overwriting another checkpoint.
            directory.mkdir(exist_ok=True)
            if directory.is_symlink() or any(directory.iterdir()):
                raise FileExistsError("UserCF requires a new or empty artifact directory.")
            for name in ("similarity.npz", "model_metadata.json", "parameters.json"):
                with (stage / name).open("rb") as source, (directory / name).open("xb") as dest:
                    shutil.copyfileobj(source, dest)

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        names = ("model_metadata.json", "similarity.npz", "parameters.json")
        if directory.is_symlink() or any((directory / name).is_symlink() for name in names):
            raise ContractError("UserCF checkpoint cannot contain symbolic links.")
        metadata_path = directory / "model_metadata.json"
        metadata = ModelArtifactMetadata.load_for_train(
            metadata_path, train, model_id=cls.model_id, model_version=cls.model_version,
        )
        matrix_path = directory / "similarity.npz"
        try:
            params = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
            fingerprint = params.pop("manifest_fingerprint")
            metadata_bytes = metadata_path.read_bytes()
            if (
                fingerprint != canonical_hash(params)
                or params.pop("format_version") != "1"
                or params.pop("orientation") != "query-user-row"
                or params.pop("metadata_sha256") != hashlib.sha256(metadata_bytes).hexdigest()
                or json.loads(metadata_bytes) != asdict(metadata)
            ):
                raise ValueError("UserCF artifact checksum or format mismatch.")
            matrix_digest = params.pop("matrix_sha256")
            input_fingerprint = params.pop("input_fingerprint")
            if set(params) != {"neighborhood_size", "shrinkage", "min_support", "block_size"}:
                raise ValueError("Unexpected UserCF parameters.")
            model = cls(**params)
            mapping, history, counts = _training_history(train)
            if input_fingerprint != _input_fingerprint(mapping, history):
                raise ContractError("UserCF checkpoint mapping or positive history mismatch.")
            # Decode the same immutable bytes checked by the manifest, even if
            # the directory entry is replaced while a reader is loading it.
            matrix_bytes = matrix_path.read_bytes()
            if matrix_digest != hashlib.sha256(matrix_bytes).hexdigest():
                raise ValueError("UserCF artifact checksum mismatch.")
            with np.load(BytesIO(matrix_bytes), allow_pickle=False) as archive:
                if sorted(archive.files) != ["data", "indices", "indptr", "shape"]:
                    raise ValueError("Unexpected UserCF matrix arrays.")
                arrays = {name: archive[name] for name in archive.files}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, BadZipFile, EOFError) as exc:
            raise ContractError(f"Cannot read UserCF artifact: {exc}") from exc
        matrix = model._restore_similarity(arrays, counts)
        model._verify_retained_votes(matrix, history, counts)
        model._state = _FittedState(metadata, mapping, history, matrix)
        return model

    def _verify_retained_votes(
        self, matrix: csr_matrix, history: csr_matrix, counts: np.ndarray,
    ) -> None:
        # Check only persisted edges. One item-axis mask bounds dense workspace.
        liked = np.zeros(history.shape[1], dtype=np.int32)
        for user in range(len(counts)):
            start, end = matrix.indptr[user:user + 2]
            if start == end:
                continue
            targets = matrix.indices[start:end]
            left, right = history.indptr[user:user + 2]
            items = history.indices[left:right]
            liked[items] = 1
            co = (history[targets] @ liked).astype(np.float64)
            liked[items] = 0
            if np.any(co < self.min_support):
                raise ContractError("UserCF retained edge lacks the declared co-positive support.")
            expected = co / np.sqrt(float(counts[user]) * counts[targets])
            expected *= co / (co + self.shrinkage)
            if not np.array_equal(expected.astype(np.float32), matrix.data[start:end]):
                raise ContractError("UserCF retained weights disagree with train and parameters.")

    def _restore_similarity(self, arrays: dict[str, np.ndarray], counts: np.ndarray) -> csr_matrix:
        users = len(counts)
        data, indices, indptr, shape = (arrays[key] for key in ("data", "indices", "indptr", "shape"))
        # Validate raw buffers before SciPy can coerce dtypes or truncate entries.
        if (
            shape.dtype != np.int64 or not np.array_equal(shape, [users, users])
            or data.dtype != np.float32 or indices.dtype != np.int32 or indptr.dtype != np.int32
            or data.ndim != 1 or indices.shape != data.shape or indptr.shape != (users + 1,)
            or indptr[0] != 0 or indptr[-1] != len(data) or np.any(indptr[1:] < indptr[:-1])
            or np.any(indices < 0) or np.any(indices >= users)
            or not np.isfinite(data).all() or np.any(data <= 0) or np.any(data > 1)
        ):
            raise ContractError("Invalid UserCF CSR shape, dtype, pointers, indices or weights.")
        degrees = np.diff(indptr)
        matrix = csr_matrix((data, indices, indptr), shape=(users, users))
        if (
            not matrix.has_canonical_format or np.any(matrix.diagonal() != 0)
            or np.any(degrees > self.neighborhood_size)
            or np.any(degrees[counts < self.min_support])
            or np.any(counts[indices] < self.min_support)
        ):
            raise ContractError("UserCF CSR violates neighborhood, diagonal or evidence constraints.")
        return matrix
