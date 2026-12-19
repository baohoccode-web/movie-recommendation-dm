"""Versioned NPZ/JSON storage with separate training and evaluation readers."""

import hashlib
import json
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

from movie_rec.contracts import BundleMetadata
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import (
    GENRE_LABELS,
    MAPPING_VERSION,
    EvaluationPartition,
    IndexMapping,
    IndexMappings,
    Interactions,
    TrainBundle,
)

SCHEMA_VERSION = "ml1m-prepared-v1"
PREPROCESSING_VERSION = "d03-v1"
TRAIN_FILES = {
    f"train/{name}"
    for name in (
        "mapping.npz",
        "ratings.npz",
        "explicit.npz",
        "observed.npz",
        "positive.npz",
        "movies.json",
        "features.npz",
        "activity.npz",
    )
}
CATALOG_FILES = {"catalog/movies.json", "catalog/users.npz"}


class PreparedDataError(ValueError):
    """Processed data is incomplete, corrupted, or incompatible."""


def canonical_hash(value) -> str:
    serialized = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def array_fingerprint(arrays: dict[str, np.ndarray]) -> str:
    """Hash names, shapes, little-endian types and contiguous values, independently of NPZ compression."""
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        digest.update(canonical_hash([name, array.dtype.str, list(array.shape)]).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _json_write(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _npz_read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _evaluation_files(name: str) -> set[str]:
    return {
        f"evaluation/{name}/{filename}"
        for filename in (
            "ratings.npz",
            "prior_observed.npz",
            "relevant.npz",
            "eligible_users.npz",
        )
    }


def _expected_files(partitions: set[str]) -> set[str]:
    if partitions not in ({"train", "validation"}, {"train", "validation", "test"}):
        raise PreparedDataError("Unexpected partition layout.")
    return (
        TRAIN_FILES
        | CATALOG_FILES
        | set().union(*(_evaluation_files(name) for name in partitions - {"train"}))
    )


def _inventory(directory: Path) -> dict:
    return {
        path.relative_to(directory).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }


def read_manifest(directory: Path) -> dict:
    try:
        path = directory / "manifest.json"
        if directory.is_symlink() or path.is_symlink():
            raise PreparedDataError("Symbolic links are not valid prepared artifacts.")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        recorded = manifest.pop("manifest_fingerprint")
        if recorded != canonical_hash(manifest):
            raise PreparedDataError("Processed manifest fingerprint mismatch.")
        manifest["manifest_fingerprint"] = recorded
        if (
            manifest["schema_version"] != SCHEMA_VERSION
            or manifest["preprocessing_version"] != PREPROCESSING_VERSION
            or manifest["mapping_version"] != MAPPING_VERSION
        ):
            raise PreparedDataError("Unsupported prepared schema or preprocessing version.")
        expected = _expected_files(set(manifest["partition_counts"]))
        if set(manifest["artifacts"]) != expected:
            raise PreparedDataError("Manifest artifact inventory is incomplete or unexpected.")
        if manifest["processed_fingerprint"] != canonical_hash(manifest["identity"]):
            raise PreparedDataError("Processed identity fingerprint mismatch.")
        for key in (
            "dataset_id",
            "source_fingerprint",
            "protocol_id",
            "config_hash",
            "cutoff_timestamps_utc",
            "schema_version",
            "preprocessing_version",
            "mapping_version",
            "split_fingerprints",
            "mapping_fingerprints",
            "artifacts",
        ):
            if manifest["identity"][key] != manifest[key]:
                raise PreparedDataError(f"Processed identity and manifest disagree: {key}")
        return manifest
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, PreparedDataError):
            raise
        raise PreparedDataError(f"Cannot read prepared manifest: {exc}") from exc


def _verify_files(directory: Path, manifest: dict, names: set[str]) -> None:
    for name in sorted(names):
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise PreparedDataError("Unsafe artifact name.")
        path = directory.joinpath(*relative.parts)
        expected = manifest["artifacts"][name]
        if any(
            directory.joinpath(*relative.parts[:i]).is_symlink()
            for i in range(1, len(relative.parts) + 1)
        ):
            raise PreparedDataError(f"Symbolic link in prepared artifact path: {name}")
        if (
            not path.is_file()
            or path.stat().st_size != expected["bytes"]
            or sha256(path) != expected["sha256"]
        ):
            raise PreparedDataError(f"Missing or corrupt prepared artifact: {name}")


def verify_prepared(directory: Path) -> dict:
    manifest = read_manifest(directory)
    _verify_files(directory, manifest, set(manifest["artifacts"]))
    return manifest


def _load_mapping(directory: Path, manifest: dict) -> IndexMappings:
    arrays = _npz_read(directory / "train/mapping.npz")
    if set(arrays) != {"user_ids", "item_ids"} or any(
        array.dtype != np.int64 for array in arrays.values()
    ):
        raise PreparedDataError("Mapping columns or dtypes disagree with prepared schema.")
    mapping = IndexMappings(IndexMapping(arrays["user_ids"]), IndexMapping(arrays["item_ids"]))
    for axis, ids in (("users", mapping.users.raw_ids), ("items", mapping.items.raw_ids)):
        if array_fingerprint({"raw_ids": ids}) != manifest["mapping_fingerprints"][axis]:
            raise PreparedDataError(f"Mapping fingerprint mismatch: {axis}")
    return mapping


def _load_ratings(path: Path, mapping: IndexMappings) -> Interactions:
    arrays = _npz_read(path)
    expected_types = {
        "user_id": np.int64,
        "item_id": np.int64,
        "rating": np.float32,
        "timestamp": np.int64,
        "user_index": np.int64,
        "item_index": np.int64,
        "unknown_user": np.bool_,
        "unknown_item": np.bool_,
    }
    if set(arrays) != set(expected_types) or any(
        array.shape != arrays["rating"].shape
        or array.ndim != 1
        or array.dtype != expected_types[key]
        for key, array in arrays.items()
    ):
        raise PreparedDataError(
            "Partition columns, dtypes or lengths disagree with prepared schema."
        )
    ratings = Interactions(
        *(
            arrays[k]
            for k in ("user_id", "item_id", "rating", "timestamp", "user_index", "item_index")
        )
    )
    if (
        not np.array_equal(ratings.unknown_user, arrays["unknown_user"])
        or not np.array_equal(ratings.unknown_item, arrays["unknown_item"])
        or not np.array_equal(mapping.users.encode(ratings.user_id), ratings.user_index)
        or not np.array_equal(mapping.items.encode(ratings.item_id), ratings.item_index)
    ):
        raise PreparedDataError("Partition mapping or unknown-ID flags disagree.")
    return ratings


def _load_csr(path: Path, shape: tuple[int, int], dtype) -> csr_matrix:
    matrix = load_npz(path)
    if (
        not isinstance(matrix, csr_matrix)
        or matrix.shape != shape
        or matrix.dtype != dtype
        or not matrix.has_canonical_format
    ):
        raise PreparedDataError(f"Invalid CSR shape or format: {path.name}")
    if dtype == np.uint8 and np.any(matrix.data != 1):
        raise PreparedDataError(f"Nonbinary interaction entries: {path.name}")
    return matrix


def _bundle_metadata(manifest: dict) -> BundleMetadata:
    return BundleMetadata(
        dataset_id=manifest["dataset_id"],
        protocol_id=manifest["protocol_id"],
        processed_fingerprint=manifest["processed_fingerprint"],
        schema_version=manifest["schema_version"],
        preprocessing_version=manifest["preprocessing_version"],
        mapping_version=manifest["mapping_version"],
        source_fingerprint=manifest["source_fingerprint"],
        train_split_fingerprint=manifest["split_fingerprints"]["train"],
        user_mapping_fingerprint=manifest["mapping_fingerprints"]["users"],
        item_mapping_fingerprint=manifest["mapping_fingerprints"]["items"],
    )


def load_train_bundle(directory: Path) -> TrainBundle:
    """Read and verify training files only. Evaluation directories may be unavailable."""
    manifest = read_manifest(directory)
    _verify_files(directory, manifest, TRAIN_FILES)
    mapping = _load_mapping(directory, manifest)
    ratings = _load_ratings(directory / "train/ratings.npz", mapping)
    if ratings.unknown_user.any() or ratings.unknown_item.any():
        raise PreparedDataError("Unknown IDs in train.")
    explicit, observed, positive = (
        _load_csr(directory / f"train/{name}.npz", mapping.shape, dtype)
        for name, dtype in (
            ("explicit", np.float32),
            ("observed", np.uint8),
            ("positive", np.uint8),
        )
    )
    metadata = json.loads((directory / "train/movies.json").read_text(encoding="utf-8"))
    features = _npz_read(directory / "train/features.npz")
    if (
        set(features) != {"genre_labels", "item_genres", "user_genre_profiles"}
        or tuple(features["genre_labels"].tolist()) != GENRE_LABELS
    ):
        raise PreparedDataError("Unexpected genre vocabulary.")
    activity = _npz_read(directory / "train/activity.npz")
    expected_activity = {
        "user_observed_count": len(mapping.users),
        "user_positive_count": len(mapping.users),
        "item_observed_count": len(mapping.items),
        "item_positive_count": len(mapping.items),
    }
    if set(activity) != set(expected_activity) or any(
        value.dtype != np.int64 or value.shape != (expected_activity[key],)
        for key, value in activity.items()
    ):
        raise PreparedDataError("Train activity axes or dtypes disagree with mapping.")
    if (
        [row["item_id"] for row in metadata] != mapping.items.raw_ids.tolist()
        or features["item_genres"].shape != (len(mapping.items), len(GENRE_LABELS))
        or features["user_genre_profiles"].shape != (len(mapping.users), len(GENRE_LABELS))
        or features["item_genres"].dtype != np.uint8
        or features["user_genre_profiles"].dtype != np.float32
    ):
        raise PreparedDataError("Train metadata or feature axes disagree with mapping.")
    return TrainBundle(
        mapping,
        ratings,
        explicit,
        observed,
        positive,
        metadata,
        features["item_genres"],
        features["user_genre_profiles"],
        activity,
        manifest["positive_threshold"],
        manifest["dataset_id"],
        manifest["protocol_id"],
        manifest["processed_fingerprint"],
        _bundle_metadata(manifest),
    )


def load_evaluation_partition(directory: Path, name: str) -> EvaluationPartition:
    manifest = read_manifest(directory)
    if name not in ("validation", "test") or name not in manifest["partition_counts"]:
        raise PreparedDataError(f"Evaluation partition unavailable: {name}")
    _verify_files(directory, manifest, _evaluation_files(name) | {"train/mapping.npz"})
    mapping = _load_mapping(directory, manifest)
    prefix = directory / "evaluation" / name
    ratings = _load_ratings(prefix / "ratings.npz", mapping)
    prior = _load_csr(prefix / "prior_observed.npz", mapping.shape, np.uint8)
    relevant = _load_csr(prefix / "relevant.npz", mapping.shape, np.uint8)
    eligible_arrays = _npz_read(prefix / "eligible_users.npz")
    if (
        set(eligible_arrays) != {"user_indices"}
        or eligible_arrays["user_indices"].dtype != np.int64
    ):
        raise PreparedDataError("Eligible user indices disagree with prepared schema.")
    eligible = eligible_arrays["user_indices"]
    if relevant.multiply(prior).nnz or not np.array_equal(
        eligible, np.flatnonzero(np.diff(relevant.indptr))
    ):
        raise PreparedDataError("Relevant items overlap prior history or eligible rows disagree.")
    return EvaluationPartition(
        name,
        mapping,
        ratings,
        prior,
        relevant,
        eligible,
        manifest["evaluation"][name],
        manifest["dataset_id"],
        manifest["protocol_id"],
        manifest["processed_fingerprint"],
        _bundle_metadata(manifest),
    )


# Explicit partition selector remains mandatory for both public names.
load_evaluation_bundle = load_evaluation_partition


def _matrix_bytes(matrix: csr_matrix) -> int:
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def _partition_details(ratings: Interactions, threshold: int) -> dict:
    return {
        "records": len(ratings),
        "users": int(np.unique(ratings.user_id).size),
        "items": int(np.unique(ratings.item_id).size),
        "positives": int((ratings.rating >= threshold).sum()),
        "min_timestamp": int(ratings.timestamp.min()) if len(ratings) else None,
        "max_timestamp": int(ratings.timestamp.max()) if len(ratings) else None,
        "array_bytes": sum(a.nbytes for a in ratings.arrays().values()),
    }


def write_prepared(
    directory: Path,
    train: TrainBundle,
    evaluation: dict[str, EvaluationPartition],
    movies: list[dict],
    users: np.ndarray,
    provenance: dict,
) -> tuple[dict, bool]:
    """Stage a complete artifact set. Identical existing sets are reused; incompatible sets fail."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=directory.parent) as temporary:
        stage = Path(temporary) / "bundle"
        (stage / "train").mkdir(parents=True)
        (stage / "catalog").mkdir()
        _json_write(stage / "catalog/movies.json", movies)
        np.savez_compressed(stage / "catalog/users.npz", user_ids=users)
        np.savez_compressed(
            stage / "train/mapping.npz",
            user_ids=train.mapping.users.raw_ids,
            item_ids=train.mapping.items.raw_ids,
        )
        np.savez_compressed(stage / "train/ratings.npz", **train.ratings.arrays())
        for name, matrix in (
            ("explicit", train.explicit),
            ("observed", train.observed),
            ("positive", train.positive),
        ):
            save_npz(stage / f"train/{name}.npz", matrix)
        _json_write(stage / "train/movies.json", train.movies)
        np.savez_compressed(
            stage / "train/features.npz",
            genre_labels=np.asarray(GENRE_LABELS),
            item_genres=train.item_genres,
            user_genre_profiles=train.user_genre_profiles,
        )
        np.savez_compressed(stage / "train/activity.npz", **train.activity)
        for name, partition in evaluation.items():
            prefix = stage / "evaluation" / name
            prefix.mkdir(parents=True)
            np.savez_compressed(prefix / "ratings.npz", **partition.ratings.arrays())
            save_npz(prefix / "prior_observed.npz", partition.prior_observed)
            save_npz(prefix / "relevant.npz", partition.relevant)
            np.savez_compressed(
                prefix / "eligible_users.npz", user_indices=partition.eligible_users
            )

        all_ratings = {
            "train": train.ratings,
            **{name: p.ratings for name, p in evaluation.items()},
        }
        counts = {
            name: _partition_details(ratings, train.threshold)
            for name, ratings in all_ratings.items()
        }
        total = sum(p["records"] for p in counts.values())
        for partition in counts.values():
            partition["fraction_of_saved_events"] = partition["records"] / total
            partition["fraction_of_full_dataset"] = (
                partition["records"] / provenance["full_dataset_records"]
            )
        split_fingerprints = {
            name: array_fingerprint(
                {
                    key: getattr(ratings, key)
                    for key in ("user_id", "item_id", "rating", "timestamp")
                }
            )
            for name, ratings in all_ratings.items()
        }
        mapping_fingerprints = {
            "users": array_fingerprint({"raw_ids": train.mapping.users.raw_ids}),
            "items": array_fingerprint({"raw_ids": train.mapping.items.raw_ids}),
        }
        artifacts = _inventory(stage)
        identity = {
            key: provenance[key]
            for key in (
                "dataset_id",
                "source_fingerprint",
                "protocol_id",
                "config_hash",
                "cutoff_timestamps_utc",
            )
        }
        identity.update(
            {
                "schema_version": SCHEMA_VERSION,
                "preprocessing_version": PREPROCESSING_VERSION,
                "mapping_version": MAPPING_VERSION,
                "split_fingerprints": split_fingerprints,
                "mapping_fingerprints": mapping_fingerprints,
                "artifacts": artifacts,
            }
        )
        manifest = {
            **provenance,
            "schema_version": SCHEMA_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "mapping_version": MAPPING_VERSION,
            "positive_threshold": train.threshold,
            "mapping_fingerprints": mapping_fingerprints,
            "split_fingerprints": split_fingerprints,
            "partition_counts": counts,
            "evaluation": {name: p.statistics for name, p in evaluation.items()},
            "train_statistics": {
                "shape": list(train.mapping.shape),
                "explicit_nnz": int(train.explicit.nnz),
                "observed_nnz": int(train.observed.nnz),
                "positive_nnz": int(train.positive.nnz),
                "zero_positive_users": int((train.activity["user_positive_count"] == 0).sum()),
                "zero_positive_items": int((train.activity["item_positive_count"] == 0).sum()),
                "genre_labels": list(GENRE_LABELS),
                "item_genres_shape": list(train.item_genres.shape),
                "user_genre_profiles_shape": list(train.user_genre_profiles.shape),
                "csr_bytes": {
                    name: _matrix_bytes(matrix)
                    for name, matrix in (
                        ("explicit", train.explicit),
                        ("observed", train.observed),
                        ("positive", train.positive),
                    )
                },
                "feature_bytes": train.item_genres.nbytes + train.user_genre_profiles.nbytes,
                "mapping_bytes": train.mapping.users.raw_ids.nbytes
                + train.mapping.items.raw_ids.nbytes,
                "activity_bytes": sum(a.nbytes for a in train.activity.values()),
            },
            "evaluation_matrix_bytes": {
                name: {
                    "prior_observed": _matrix_bytes(p.prior_observed),
                    "relevant": _matrix_bytes(p.relevant),
                }
                for name, p in evaluation.items()
            },
            "artifacts": artifacts,
            "identity": identity,
            "processed_fingerprint": canonical_hash(identity),
        }
        manifest["manifest_fingerprint"] = canonical_hash(manifest)
        _json_write(stage / "manifest.json", manifest)
        verify_prepared(stage)
        if directory.exists() or directory.is_symlink():
            previous = verify_prepared(directory)
            if previous["processed_fingerprint"] != manifest["processed_fingerprint"]:
                raise PreparedDataError(
                    "Existing prepared bundle is incompatible; preserve it and choose a new protocol or output root."
                )
            return previous, True
        try:
            stage.rename(directory)
        except OSError:
            if directory.is_dir():
                previous = verify_prepared(directory)
                if previous["processed_fingerprint"] == manifest["processed_fingerprint"]:
                    return previous, True
            raise
        return manifest, False
