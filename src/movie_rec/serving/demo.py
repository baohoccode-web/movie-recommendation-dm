"""Load the frozen X01 checkpoints for local train-only recommendations."""

from dataclasses import asdict, dataclass
from pathlib import Path

from movie_rec.contracts import (
    ContractError,
    ModelArtifactMetadata,
    Recommender,
    require_bundle_metadata,
)
from movie_rec.data.preparation import TrainBundle
from movie_rec.data.prepared_io import canonical_hash, load_train_bundle
from movie_rec.evaluation.recommendation import recommend_from_train
from movie_rec.experiments.artifacts import digest, read
from movie_rec.experiments.runner import MODELS

__all__ = ["DEMO_RUNS", "load_demo_model", "load_demo_train", "recommend_from_train"]

DATASET = "ml1m"
PROTOCOL = "warm_topk_v1"
FINGERPRINT = "515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c"


@dataclass(frozen=True)
class DemoRun:
    name: str
    run_id: str
    manifest_sha256: str
    seed: int | None = None


# X01 final results, section 5: the validation checkpoints loaded by X01-D.
DEMO_RUNS = {
    "pop": DemoRun(
        "Most Popular",
        "20261223T085023Z-f9de5ce303e2",
        "93681006ee4d500c02f69a4fb936e9595636a0d89fde7367cb9dc8128e9771be",
    ),
    "itemcf": DemoRun(
        "ItemCF",
        "20261223T085058Z-bb19b00cd28a",
        "bff0ece630f42d66d44333d2275d39378cc75ff1e1cbde0e04a03201ef518042",
    ),
    "content": DemoRun(
        "Content",
        "20261223T090833Z-791a1e0fd728",
        "24db713bab42d41021b59c301f9743dbefe3e96c4cfe372009bc51fd116f9e52",
    ),
    "usercf": DemoRun(
        "UserCF",
        "20261223T085221Z-df730bd56809",
        "1472335543a23155733f705922176880377cee5cc9535c477c5b6ee5d331bebe",
    ),
    "fpgrowth": DemoRun(
        "FP-Growth",
        "20261223T090030Z-0e66b6016ba3",
        "8fe305b5501b4b43d7be1108bcc1b2bca5f35db18309e01f77463999f71e4aaa",
    ),
    "ease": DemoRun(
        "EASE",
        "20261223T090045Z-7cb6966c29ab",
        "a8f9f12eaeed38dff8dc3cc453b8df5ff0b0b9ed7ad78ef1367cafc95a8bf419",
    ),
    "bpr": DemoRun(
        "BPR-MF",
        "20261223T090157Z-a22845154fdb",
        "cba1adced435f7aff2990d07e3ff25495138e85a91a58bef207c47d3c4840052",
        42,
    ),
    "lightgcn": DemoRun(
        "LightGCN",
        "20261223T090324Z-d4ecff16d4f2",
        "7834e50ba9b2be1b06cde553f1cf632f4babb5bde6545f7591a532bd9e81f4ac",
        42,
    ),
}


def _check_train(train: TrainBundle) -> None:
    meta = require_bundle_metadata(train)
    if (meta.dataset_id, meta.protocol_id, meta.processed_fingerprint) != (
        DATASET,
        PROTOCOL,
        FINGERPRINT,
    ):
        raise ContractError("Train bundle does not match the selected X01 checkpoints.")


def load_demo_train(directory: Path) -> TrainBundle:
    train = load_train_bundle(directory)
    _check_train(train)
    return train


def load_demo_model(train: TrainBundle, artifact_root: Path, model_id: str) -> Recommender:
    """Verify the selected checkpoint evidence and load the adapter for CPU scoring."""
    _check_train(train)
    run = DEMO_RUNS[model_id]
    adapter, version = MODELS[model_id]
    directory = artifact_root / DATASET / PROTOCOL / model_id / run.run_id
    manifest_path = directory / "manifest.json"
    if digest(manifest_path) != run.manifest_sha256:
        raise ContractError(f"X01 manifest checksum mismatch: {manifest_path}")
    manifest = read(manifest_path)
    frozen = read(directory / "frozen.json")
    config = read(directory / "config.json")
    data = asdict(require_bundle_metadata(train))
    if (
        frozen["validation_manifest_sha256"] != run.manifest_sha256
        or manifest["run_id"] != run.run_id
        or manifest["partition"] != "validation"
        or manifest["config_hash"] != canonical_hash(config)
        or manifest["model_id"] != model_id
        or config["model"]["id"] != model_id
        or config["version"] != version
        or manifest["seed"] != run.seed
        or config["seed"] != run.seed
        or manifest["data"] != data
        or config["data"] != data
    ):
        raise ContractError(f"X01 checkpoint provenance mismatch: {directory}")

    checkpoint = directory / "checkpoint"
    expected = {
        name: sha for name, sha in manifest["files"].items() if name.startswith("checkpoint/")
    }
    actual = {
        path.relative_to(directory).as_posix(): digest(path)
        for path in checkpoint.rglob("*")
        if path.is_file()
    }
    if not expected or actual != expected:
        raise ContractError(f"Missing or corrupted X01 checkpoint files: {checkpoint}")
    ModelArtifactMetadata.load_for_train(
        checkpoint / "model_metadata.json", train, model_id=model_id, model_version=version
    )
    return adapter.load(checkpoint, train)
