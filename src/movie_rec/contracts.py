"""D04 proposed shared model/score boundary and versioned compatibility metadata."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self

if TYPE_CHECKING:
    from movie_rec.data.preparation import EvaluationPartition, TrainBundle

CONTRACT_VERSION = "shared-data-v1"


class ContractError(ValueError):
    """A model, score, or prepared bundle violates the shared boundary."""


class UnknownEntityError(ContractError):
    """Raw ID is absent from the train mapping."""


@dataclass(frozen=True)
class BundleMetadata:
    """Fingerprint information only, with no paths or held-out labels."""

    dataset_id: str
    protocol_id: str
    processed_fingerprint: str
    schema_version: str
    preprocessing_version: str
    mapping_version: str
    source_fingerprint: str
    train_split_fingerprint: str
    user_mapping_fingerprint: str
    item_mapping_fingerprint: str


def require_bundle_metadata(bundle: TrainBundle | EvaluationPartition) -> BundleMetadata:
    metadata = bundle.metadata
    if not isinstance(metadata, BundleMetadata) or (
        bundle.dataset_id,
        bundle.protocol_id,
        bundle.processed_fingerprint,
    ) != (
        metadata.dataset_id,
        metadata.protocol_id,
        metadata.processed_fingerprint,
    ):
        raise ContractError("Verified bundle metadata is required; load the prepared artifact.")
    return metadata


def require_compatible_bundles(train: TrainBundle, evaluation: EvaluationPartition) -> None:
    if require_bundle_metadata(train) != require_bundle_metadata(evaluation):
        raise ContractError("Training and evaluation bundle fingerprints or schemas differ.")


@dataclass(frozen=True)
class ModelCapabilities:
    """An opt-in requires legitimate scoring evidence for zero-positive items."""

    supports_zero_positive_items: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.supports_zero_positive_items, bool):
            raise ContractError("Zero-positive scoring capability must be a boolean.")


@dataclass(frozen=True)
class ModelArtifactMetadata:
    """Sidecar contract for future model state; validate before loading state."""

    model_id: str
    model_version: str
    data: BundleMetadata
    contract_version: str = CONTRACT_VERSION

    @classmethod
    def from_train(cls, model_id: str, model_version: str, train: TrainBundle) -> Self:
        if (
            not isinstance(model_id, str)
            or not model_id
            or not isinstance(model_version, str)
            or not model_version
        ):
            raise ContractError("Model ID and version must be specified.")
        return cls(model_id, model_version, require_bundle_metadata(train))

    def save(self, path: Path) -> None:
        """Create a metadata file in the model artifact directory without replacing it."""
        with path.open("x", encoding="utf-8") as stream:
            json.dump(asdict(self), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    @classmethod
    def load_for_train(
        cls, path: Path, train: TrainBundle, *, model_id: str, model_version: str
    ) -> Self:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["data"] = BundleMetadata(**raw["data"])
            metadata = cls(**raw)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ContractError(f"Cannot read model artifact metadata: {exc}") from exc
        # Do not infer an omitted contract version from the constructor default.
        if raw.get("contract_version") != CONTRACT_VERSION or metadata != cls.from_train(
            model_id, model_version, train
        ):
            raise ContractError(
                "Model artifact contract, model version, or data fingerprint mismatch."
            )
        return metadata


class Scorer(Protocol):
    """Score raw IDs, not internal contiguous indices."""

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> Mapping[int, float]:
        """Return finite scores for candidate items; omit unavailable scores."""
        ...


class Recommender(Scorer, Protocol):
    """Future model adapter contract; batching remains optional."""

    @property
    def capabilities(self) -> ModelCapabilities: ...

    def fit(self, train: TrainBundle) -> None:
        """Fit exclusively on the supplied training bundle."""
        ...

    def save(self, directory: Path) -> None:
        """Persist model state plus ModelArtifactMetadata."""
        ...

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        """Validate metadata against train before restoring state."""
        ...
