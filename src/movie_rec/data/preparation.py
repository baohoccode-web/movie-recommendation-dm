"""D03 train-only mappings, sparse representations, and evaluation inputs."""

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from movie_rec.contracts import BundleMetadata, UnknownEntityError
from movie_rec.data.eda_readiness import cohort_audit
from movie_rec.data.eda_temporal import global_temporal_split
from movie_rec.data.validation import GENRES

GENRE_LABELS = tuple(sorted(GENRES))
UNKNOWN_INDEX = -1
MAPPING_VERSION = "sorted-raw-id-v1"


def _integer_array(values) -> np.ndarray:
    array = np.asarray(values)
    if array.size and array.dtype.kind not in {"i", "u"}:
        raise TypeError("Raw IDs and internal indices must be integers.")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError("ID exceeds the signed int64 representation.")
    return array.astype(np.int64, copy=False)


@dataclass(frozen=True)
class IndexMapping:
    """Sorted raw IDs define contiguous internal indices; unknown IDs encode as -1."""

    raw_ids: np.ndarray

    def __post_init__(self) -> None:
        ids = _integer_array(self.raw_ids).copy()
        if ids.ndim != 1 or np.any(ids[1:] <= ids[:-1]):
            raise ValueError("Mapping IDs must be one-dimensional, unique and ascending.")
        ids.setflags(write=False)
        object.__setattr__(self, "raw_ids", ids)

    def encode(self, raw_ids) -> np.ndarray:
        values = _integer_array(raw_ids)
        flat = values.ravel()
        positions = np.searchsorted(self.raw_ids, flat)
        result = np.full(flat.shape, UNKNOWN_INDEX, dtype=np.int64)
        inside = np.flatnonzero(positions < len(self.raw_ids))
        matches = inside[self.raw_ids[positions[inside]] == flat[inside]]
        result[matches] = positions[matches]
        return result.reshape(values.shape)

    def decode(self, indices) -> np.ndarray:
        indices = _integer_array(indices)
        if np.any(indices < 0) or np.any(indices >= len(self.raw_ids)):
            raise IndexError("Unknown or out-of-range internal index.")
        return self.raw_ids[indices]

    def __len__(self) -> int:
        return len(self.raw_ids)


@dataclass(frozen=True)
class IndexMappings:
    users: IndexMapping
    items: IndexMapping

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "IndexMappings":
        return cls(
            IndexMapping(np.unique(train["user_id"])), IndexMapping(np.unique(train["item_id"]))
        )

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.users), len(self.items)


@dataclass(frozen=True)
class Interactions:
    """Canonical partition columns. Raw values are preserved even for unknown IDs."""

    user_id: np.ndarray
    item_id: np.ndarray
    rating: np.ndarray
    timestamp: np.ndarray
    user_index: np.ndarray
    item_index: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, mapping: IndexMappings) -> "Interactions":
        users = frame["user_id"].to_numpy(dtype=np.int64, copy=True)
        items = frame["item_id"].to_numpy(dtype=np.int64, copy=True)
        return cls(
            users,
            items,
            frame["rating"].to_numpy(dtype=np.float32, copy=True),
            frame["timestamp"].to_numpy(dtype=np.int64, copy=True),
            mapping.users.encode(users),
            mapping.items.encode(items),
        )

    @property
    def unknown_user(self) -> np.ndarray:
        return self.user_index == UNKNOWN_INDEX

    @property
    def unknown_item(self) -> np.ndarray:
        return self.item_index == UNKNOWN_INDEX

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            name: getattr(self, name)
            for name in (
                "user_id",
                "item_id",
                "rating",
                "timestamp",
                "user_index",
                "item_index",
                "unknown_user",
                "unknown_item",
            )
        }

    def __len__(self) -> int:
        return len(self.rating)


def _binary_matrix(rows: np.ndarray, columns: np.ndarray, shape: tuple[int, int]) -> csr_matrix:
    matrix = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, columns)), shape=shape)
    matrix.data.fill(1)
    matrix.sort_indices()
    return matrix


def _observed_matrix(ratings: Interactions, shape: tuple[int, int]) -> csr_matrix:
    known = ~(ratings.unknown_user | ratings.unknown_item)
    return _binary_matrix(ratings.user_index[known], ratings.item_index[known], shape)


def _row_items(matrix: csr_matrix, user_index: int) -> np.ndarray:
    if not 0 <= user_index < matrix.shape[0]:
        raise IndexError("Unknown or out-of-range user index.")
    start, end = matrix.indptr[user_index : user_index + 2]
    return matrix.indices[start:end].copy()


def _unseen_items(matrix: csr_matrix, user_index: int) -> np.ndarray:
    return np.setdiff1d(
        np.arange(matrix.shape[1], dtype=np.int64),
        _row_items(matrix, user_index),
        assume_unique=True,
    )


def normalize_movies(movies: pd.DataFrame) -> list[dict]:
    """Movie metadata in raw ID order with an explicit multi-label genre list."""
    return [
        {"item_id": int(item), "title": str(title), "genres": str(genres).split("|")}
        for item, title, genres in movies.sort_values("item_id").itertuples(index=False, name=None)
    ]


@dataclass(frozen=True)
class TrainBundle:
    """The only bundle model fitting needs; all axes and values come from train."""

    mapping: IndexMappings
    ratings: Interactions
    explicit: csr_matrix
    observed: csr_matrix
    positive: csr_matrix
    movies: list[dict]
    item_genres: np.ndarray
    user_genre_profiles: np.ndarray
    activity: dict[str, np.ndarray]
    threshold: int
    dataset_id: str | None = None
    protocol_id: str | None = None
    processed_fingerprint: str | None = None
    metadata: BundleMetadata | None = None

    @property
    def catalog_ids(self) -> tuple[int, ...]:
        """Raw train-catalog IDs in internal item-index order."""
        return tuple(self.mapping.items.raw_ids.tolist())

    @property
    def popularity(self) -> np.ndarray:
        """Train positive item counts in internal item-index order."""
        return self.activity["item_positive_count"].copy()

    @property
    def positive_pairs(self) -> np.ndarray:
        users, items = self.positive.nonzero()
        return np.column_stack((users, items)).astype(np.int64, copy=False)

    def positive_basket(self, user_index: int) -> np.ndarray:
        """FP-Growth transaction in mapped item IDs, empty for zero-positive users."""
        return _row_items(self.positive, user_index)

    def negative_pool(self, user_index: int) -> np.ndarray:
        """BPR candidates unobserved in train, including items with no train positive."""
        return _unseen_items(self.observed, user_index)

    def graph_edges(self) -> np.ndarray:
        """One user-to-item edge per train positive, with disjoint graph node spaces."""
        pairs = self.positive_pairs
        return np.stack((pairs[:, 0], pairs[:, 1] + len(self.mapping.users)))


@dataclass(frozen=True)
class EvaluationPartition:
    name: str
    mapping: IndexMappings
    ratings: Interactions
    prior_observed: csr_matrix
    relevant: csr_matrix
    eligible_users: np.ndarray
    statistics: dict
    dataset_id: str | None = None
    protocol_id: str | None = None
    processed_fingerprint: str | None = None
    metadata: BundleMetadata | None = None

    @property
    def eligible_user_ids(self) -> tuple[int, ...]:
        return tuple(self.mapping.users.decode(self.eligible_users).tolist())

    @property
    def candidate_catalog_ids(self) -> tuple[int, ...]:
        return tuple(self.mapping.items.raw_ids.tolist())

    def _user_index(self, user_id: int) -> int:
        encoded = self.mapping.users.encode(user_id)
        if encoded.ndim != 0:
            raise TypeError("Expected one raw user ID.")
        index = int(encoded)
        if index == UNKNOWN_INDEX:
            raise UnknownEntityError(f"Raw user ID {user_id} is absent from train mapping.")
        return index

    def is_eligible(self, user_id: int) -> bool:
        try:
            index = self._user_index(user_id)
        except UnknownEntityError:
            return False
        return bool(index in self.eligible_users)

    def candidate_ids(self, user_id: int) -> tuple[int, ...]:
        """Public raw-ID boundary, including candidates with zero train positives."""
        return tuple(
            self.mapping.items.decode(self.candidate_indices(self._user_index(user_id))).tolist()
        )

    def relevant_ids(self, user_id: int) -> tuple[int, ...]:
        return tuple(
            self.mapping.items.decode(self.relevant_indices(self._user_index(user_id))).tolist()
        )

    def prior_observed_ids(self, user_id: int) -> tuple[int, ...]:
        return tuple(
            self.mapping.items.decode(
                _row_items(self.prior_observed, self._user_index(user_id))
            ).tolist()
        )

    def candidate_indices(self, user_index: int) -> np.ndarray:
        """Full train catalog minus all prior rated items for the known user."""
        return _unseen_items(self.prior_observed, user_index)

    def relevant_indices(self, user_index: int) -> np.ndarray:
        return _row_items(self.relevant, user_index)


# D04 public name. The D03 name and index-oriented methods remain compatible.
EvaluationBundle = EvaluationPartition


def build_train(train: pd.DataFrame, movies: pd.DataFrame, threshold: int) -> TrainBundle:
    if train.empty:
        raise ValueError("A nonempty training partition is required.")
    if train.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Train contains duplicate user-item pairs; review raw validation.")
    mapping = IndexMappings.fit(train)
    ratings = Interactions.from_frame(train, mapping)
    shape = mapping.shape
    explicit = csr_matrix((ratings.rating, (ratings.user_index, ratings.item_index)), shape=shape)
    explicit.sort_indices()
    observed = _observed_matrix(ratings, shape)
    liked = ratings.rating >= threshold
    positive = _binary_matrix(ratings.user_index[liked], ratings.item_index[liked], shape)
    activity = {
        "user_observed_count": np.diff(observed.indptr).astype(np.int64),
        "user_positive_count": np.diff(positive.indptr).astype(np.int64),
        "item_observed_count": np.bincount(observed.indices, minlength=shape[1]).astype(np.int64),
        "item_positive_count": np.bincount(positive.indices, minlength=shape[1]).astype(np.int64),
    }
    selected_movies = movies[movies["item_id"].isin(mapping.items.raw_ids)]
    metadata = normalize_movies(selected_movies)
    if [row["item_id"] for row in metadata] != mapping.items.raw_ids.tolist():
        raise ValueError("Train catalog metadata is missing or has duplicate IDs.")
    label_indices = {label: index for index, label in enumerate(GENRE_LABELS)}
    item_genres = np.zeros((shape[1], len(GENRE_LABELS)), dtype=np.uint8)
    for index, movie in enumerate(metadata):
        for genre in movie["genres"]:
            item_genres[index, label_indices[genre]] = 1
    sums = positive.astype(np.float32) @ item_genres.astype(np.float32)
    counts = activity["user_positive_count"][:, None]
    profiles = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return TrainBundle(
        mapping,
        ratings,
        explicit,
        observed,
        positive,
        metadata,
        item_genres,
        profiles,
        activity,
        threshold,
    )


def build_evaluation(
    name: str,
    train: TrainBundle,
    train_frame: pd.DataFrame,
    partition: pd.DataFrame,
    prior_frame: pd.DataFrame,
    prior_observed: csr_matrix,
    k_values: list[int],
) -> EvaluationPartition:
    ratings = Interactions.from_frame(partition, train.mapping)
    known_positive = ~(ratings.unknown_user | ratings.unknown_item) & (
        ratings.rating >= train.threshold
    )
    rows = ratings.user_index[known_positive]
    columns = ratings.item_index[known_positive]
    warm = train.activity["user_positive_count"][rows] > 0
    rows, columns = rows[warm], columns[warm]
    if len(rows):
        not_seen = np.asarray(prior_observed[rows, columns]).ravel() == 0
        rows, columns = rows[not_seen], columns[not_seen]
    relevant = _binary_matrix(rows, columns, train.mapping.shape)
    eligible = np.flatnonzero(np.diff(relevant.indptr)).astype(np.int64)
    candidate_counts = train.mapping.shape[1] - np.diff(prior_observed.indptr)[eligible]
    audit = cohort_audit(
        train_frame, partition, prior_frame, train.threshold, k_values, include_profiles=False
    )
    actual = (len(eligible), relevant.nnz, int(candidate_counts.sum()))
    expected = (
        audit["eligible_users"],
        audit["eligible_relevant_pairs"],
        audit["total_candidate_scores"],
    )
    if actual != expected:
        raise ValueError(
            f"Evaluation matrix disagrees with independent D02 cohort audit for {name}."
        )
    stats = {
        key: audit[key]
        for key in (
            "partition_events",
            "partition_users",
            "partition_items",
            "cold_users_vs_train",
            "cold_items_vs_train",
            "new_users_vs_prior",
            "new_items_vs_prior",
            "eligible_users",
            "eligible_relevant_pairs",
            "distinct_relevant_items",
            "exclusive_exclusion_funnel",
            "positive_pair_funnel",
            "relevant_items_per_eligible_user",
            "candidates_per_eligible_user",
            "total_candidate_scores",
            "eligible_users_with_at_least_k_candidates",
        )
    }
    stats.update(
        {
            "unknown_user_events": int(ratings.unknown_user.sum()),
            "unknown_item_events": int(ratings.unknown_item.sum()),
            "events_with_any_unknown_id": int((ratings.unknown_user | ratings.unknown_item).sum()),
        }
    )
    return EvaluationPartition(
        name, train.mapping, ratings, prior_observed, relevant, eligible, stats
    )


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["timestamp", "user_id", "item_id"], kind="stable").reset_index(
        drop=True
    )


def prepare_partitions(
    ratings: pd.DataFrame, primary: dict, protocol: dict
) -> tuple[dict, list[dict]]:
    """Reuse audited global split; sensitivity partitions only the fixed development horizon."""
    if ratings.empty or ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Expected a nonempty, unique-pair dataset validated by D01.")
    train, validation, test, boundaries = global_temporal_split(ratings, primary["fractions"])
    primary_cutoffs = [row["timestamp"] for row in boundaries]
    expected = primary.get("cutoff_timestamps_utc")
    if expected is not None and expected != primary_cutoffs:
        raise ValueError(
            f"Computed primary cutoffs {primary_cutoffs} disagree with approved {expected}."
        )
    if protocol["id"] == primary["id"]:
        partitions = {
            "train": _ordered(train),
            "validation": _ordered(validation),
            "test": _ordered(test),
        }
        expected_rows = len(ratings)
    elif protocol["split"] == "global_temporal_development":
        development = pd.concat([train, validation], ignore_index=True)
        fraction = Fraction(*protocol["train_fraction_of_development"])
        rank = math.ceil(len(development) * fraction)
        timestamps = np.sort(development["timestamp"].to_numpy())
        cutoff = int(timestamps[rank - 1])
        through = int(np.searchsorted(timestamps, cutoff, side="right"))
        before = int(np.searchsorted(timestamps, cutoff, side="left"))
        boundaries = [
            {
                "target_cumulative_rows": rank,
                "timestamp": cutoff,
                "utc": pd.to_datetime(cutoff, unit="s", utc=True).isoformat(),
                "tied_rows": through - before,
                "actual_cumulative_rows": through,
                "overshoot_rows": through - rank,
            },
            boundaries[1],
        ]
        expected = protocol.get("cutoff_timestamps_utc")
        if expected is not None and expected != [cutoff, primary_cutoffs[1]]:
            raise ValueError("Development sensitivity cutoff disagrees with approved D02 audit.")
        partitions = {
            "train": _ordered(development[development["timestamp"] <= cutoff]),
            "validation": _ordered(development[development["timestamp"] > cutoff]),
        }
        expected_rows = len(development)
    else:
        raise ValueError("Unsupported split protocol.")
    if sum(map(len, partitions.values())) != expected_rows:
        raise ValueError("Split is incomplete.")
    chronological = [frame for frame in partitions.values() if len(frame)]
    if any(
        left["timestamp"].max() >= right["timestamp"].min()
        for left, right in pairwise(chronological)
    ):
        raise ValueError("Split partitions overlap in time or split timestamp ties.")
    return partitions, boundaries


def build_bundles(
    partitions: dict, movies: pd.DataFrame, threshold: int, k_values: list[int]
) -> tuple[TrainBundle, dict[str, EvaluationPartition]]:
    train_frame = partitions["train"]
    train = build_train(train_frame, movies, threshold)
    prior_frame = train_frame
    prior_observed = train.observed
    evaluation = {}
    for name in ("validation", "test"):
        if name not in partitions:
            continue
        partition = partitions[name]
        evaluation[name] = build_evaluation(
            name, train, train_frame, partition, prior_frame, prior_observed, k_values
        )
        if name == "validation" and "test" in partitions:
            prior_observed = prior_observed.maximum(
                _observed_matrix(evaluation[name].ratings, train.mapping.shape)
            ).tocsr()
            prior_frame = pd.concat([prior_frame, partition], ignore_index=True)
    return train, evaluation
