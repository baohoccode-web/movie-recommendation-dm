"""Validation, explicit freeze and checkpoint-only final evaluation."""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from movie_rec.contracts import ModelArtifactMetadata, require_bundle_metadata
from movie_rec.data.prepare import read_protocol
from movie_rec.data.prepared_io import (
    canonical_hash,
    load_evaluation_bundle,
    load_train_bundle,
    read_manifest,
)
from movie_rec.evaluation.evaluator import _evaluate, _test_scope
from movie_rec.experiments.artifacts import digest, environment, finish, inventory, read, write
from movie_rec.experiments.evidence import verify_evidence
from movie_rec.models.bpr import BPRMF
from movie_rec.models.content import ContentBased
from movie_rec.models.ease import EASE
from movie_rec.models.fpgrowth import FPGrowth
from movie_rec.models.itemcf import ItemCF
from movie_rec.models.lightgcn import LightGCN
from movie_rec.models.pop import MostPopular
from movie_rec.models.usercf import UserCF

MODELS = {
    "pop": (MostPopular, MostPopular.model_version),
    "itemcf": (ItemCF, ItemCF.model_version),
    "content": (ContentBased, ContentBased.model_version),
    "ease": (EASE, EASE.model_version),
    "fpgrowth": (FPGrowth, FPGrowth.model_version),
    "usercf": (UserCF, UserCF.model_version),
    "bpr": (BPRMF, BPRMF.model_version),
    "lightgcn": (LightGCN, LightGCN.model_version),
}


def resolve(train, model_id, manifest):
    meta = require_bundle_metadata(train)
    benchmark = read(Path("configs/experiments/ml1m_benchmark.json"))
    if (
        meta.dataset_id != benchmark["dataset"]
        or model_id not in benchmark["models"]
        or model_id not in MODELS
    ):
        raise ValueError("Unknown dataset or unimplemented model")
    primary = benchmark["protocol"]
    if primary != "warm_topk_v1":
        raise ValueError("Expected primary ML1M protocol")
    if meta.protocol_id not in (primary, "warm_topk_dev70_v1"):
        raise ValueError("Unsupported protocol")
    approved, protocol, _ = read_protocol(Path("."), meta.protocol_id)
    expected_hash = canonical_hash(
        {
            "primary": approved,
            "resolved": protocol,
            "dataset": read(Path("configs/datasets/ml1m.json")),
        }
    )
    if (
        manifest["processed_fingerprint"] != meta.processed_fingerprint
        or manifest["protocol_id"] != meta.protocol_id
        or manifest["dataset_id"] != meta.dataset_id
        or manifest["config_hash"] != expected_hash
        or manifest["resolved_protocol"] != protocol
        or manifest["cutoff_timestamps_utc"] != protocol["cutoff_timestamps_utc"]
        or manifest["positive_threshold"] != train.threshold
        or protocol["positive_rating_threshold"] != train.threshold
        or protocol["exclude_prior_rated"] is not True
        or protocol["ranking"] != "full"
        or protocol["fit"] != "train_only"
    ):
        raise ValueError("Evaluation protocol disagrees with D03 prepared data")
    if protocol["primary_metric"] != "ndcg@10" or 10 not in protocol["k"]:
        raise ValueError("Missing primary metric")
    model = read(Path("configs/models") / f"{model_id}.json")
    if model["id"] != model_id:
        raise ValueError("Invalid model config")
    return {
        "data": asdict(meta),
        "model": model,
        "version": MODELS[model_id][1],
        "protocol": protocol,
        "novelty_alpha": benchmark["novelty_alpha"],
        "seed": model["params"].get("seed"),
        "device": model["params"].get("device", "cpu"),
    }


def experiment_hash(config: dict) -> str:
    """Identify a scientific run independently of labels and tuning metadata."""
    alpha = config["novelty_alpha"]
    if isinstance(alpha, bool) or alpha != 1:
        raise ValueError("E01 fixes novelty_alpha at 1")
    protocol = config["protocol"]
    return canonical_hash(
        {
            "data": config["data"],
            "model_id": config["model"]["id"],
            "params": config["model"]["params"],
            "version": config["version"],
            "seed": config["seed"],
            "protocol": {
                key: value
                for key, value in protocol.items()
                if key not in {"status", "description", "seeds", "tune_max_trials"}
            },
            "novelty_alpha": float(alpha),
        }
    )


def verify_validation(directory: Path):
    manifest = read(directory / "manifest.json")
    config = read(directory / "config.json")
    if (
        config["protocol"]["id"] != "warm_topk_v1"
        or manifest["partition"] != "validation"
        or manifest["files"] != inventory(directory)
        or manifest["config_hash"] != canonical_hash(config)
        or manifest.get("experiment_hash") != experiment_hash(config)
        or config["data"]["protocol_id"] != config["protocol"]["id"]
    ):
        raise ValueError("Expected intact primary validation artifacts")
    verify_evidence(directory, manifest, config)
    return manifest


def freeze(directory: Path):
    """Explicit selection after validation. Never invoked by a validation run."""
    verify_validation(directory)
    write(
        directory / "frozen.json",
        {"validation_manifest_sha256": digest(directory / "manifest.json")},
    )


def verify_frozen(directory: Path, config: dict, env: dict):
    manifest = verify_validation(directory)
    lock = read(directory / "frozen.json")
    if (
        lock["validation_manifest_sha256"] != digest(directory / "manifest.json")
        or manifest["config_hash"] != canonical_hash(config)
        or any(
            manifest["environment"][key] != env[key]
            for key in ("source_hash", "lock_hash", "packages", "python")
        )
    ):
        raise ValueError("Frozen configuration, code or dependencies differ")


def run(data: Path, model_id="pop", *, root=Path("artifacts"), frozen: Path | None = None):
    train = load_train_bundle(data)
    config = resolve(train, model_id, read_manifest(data))
    env = environment()
    partition = "test" if frozen is not None else "validation"
    adapter, version = MODELS[model_id]
    load_seconds = None
    if frozen is not None:
        verify_frozen(frozen, config, env)
        ModelArtifactMetadata.load_for_train(
            frozen / "checkpoint" / "model_metadata.json",
            train,
            model_id=model_id,
            model_version=version,
        )
        start = perf_counter()
        model = adapter.load(frozen / "checkpoint", train)
        load_seconds = perf_counter() - start
        fit_seconds = None
    else:
        model = adapter(**config["model"]["params"])
        start = perf_counter()
        model.fit(train)
        fit_seconds = perf_counter() - start
    now = datetime.now(UTC)
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    base = root / train.dataset_id / train.protocol_id / model_id
    if frozen is not None:
        run_id = "test-" + experiment_hash(config)
    directory = base / run_id
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "logs").mkdir()
    write(directory / "config.json", config)
    checkpoint = directory / "checkpoint"
    checkpoint.mkdir(exist_ok=False)
    model.save(checkpoint)
    metadata = ModelArtifactMetadata.load_for_train(
        checkpoint / "model_metadata.json", train, model_id=model_id, model_version=version
    )
    evaluation = load_evaluation_bundle(data, partition)
    start = perf_counter()
    if evaluation.name != partition:
        raise ValueError("Unexpected evaluation partition")
    ks = tuple(config["protocol"]["k"])
    token = None
    if frozen is not None:
        token = _test_scope.set((train, evaluation, model, metadata, ks))
    try:
        report = _evaluate(
            train,
            evaluation,
            model,
            checkpoint_metadata=metadata,
            ks=ks,
            novelty_alpha=config["novelty_alpha"],
        )
    finally:
        if token is not None:
            _test_scope.reset(token)
    timing = {
        "checkpoint_load_seconds": load_seconds,
        "fit_seconds": fit_seconds,
        "evaluation_seconds": perf_counter() - start,
        "recommendation_seconds": report["recommendation_seconds"],
    }
    manifest = {
        "run_id": run_id,
        "created_utc": now.isoformat(),
        "partition": partition,
        "config_hash": canonical_hash(config),
        "experiment_hash": experiment_hash(config),
        "environment": env,
        "timing": timing,
        "data": config["data"],
        "model_id": model_id,
        "seed": config["seed"],
        "device": config["device"],
        "peak_vram_bytes": None,
        "validation_manifest_sha256": digest(frozen / "manifest.json") if frozen else None,
    }
    finish(directory, report, manifest)
    return directory
