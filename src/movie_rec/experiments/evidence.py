"""Check the contents of validation runs independently of their file inventory."""

from dataclasses import asdict
from math import isclose, isfinite
from pathlib import Path
from re import fullmatch

import pandas as pd

from movie_rec.contracts import BundleMetadata, ModelArtifactMetadata
from movie_rec.data.prepared_io import canonical_hash
from movie_rec.experiments.artifacts import read
from movie_rec.models.ease import read_ease_weights

METRICS = ("precision", "recall", "ndcg", "novelty")
REQUIRED = {
    "config.json",
    "metrics.json",
    "per_user.parquet",
    "logs/timing.json",
    "checkpoint/model_metadata.json",
}


def _verify_no_rule_rate(report: dict, count: int) -> None:
    diagnostic = report.get("model_diagnostics")
    if not isinstance(diagnostic, dict) or not diagnostic:
        raise ValueError("Missing NoRuleRate diagnostics")
    numerator = diagnostic.get("no_rule_user_count")
    denominator = diagnostic.get("users_evaluated")
    rate = diagnostic.get("no_rule_rate")
    if (
        type(numerator) is not int
        or type(denominator) is not int
        or denominator != count
        or not 0 <= numerator <= denominator
        or type(rate) not in (float, int)
        or rate != numerator / denominator
    ):
        raise ValueError("Inconsistent NoRuleRate diagnostics")


def verify_evidence(directory: Path, manifest: dict, config: dict) -> None:
    files = set(manifest["files"])
    model_id = config["model"]["id"]
    extra = {
        "pop": {"checkpoint/pop_counts.json"},
        "fpgrowth": {"checkpoint/fpgrowth.json", "checkpoint/rules.npz"},
    }
    required = REQUIRED | extra.get(model_id, set())
    if not required <= files:
        raise ValueError("Incomplete validation evidence")
    if model_id == "fpgrowth":
        checkpoint = read(directory / "checkpoint/fpgrowth.json")
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("version") != config["version"]
            or checkpoint.get("params") != config["model"]["params"]
            or checkpoint.get("sha256") != manifest["files"]["checkpoint/rules.npz"]
        ):
            raise ValueError("FP-Growth checkpoint disagrees with validation run")
    data = BundleMetadata(**config["data"])
    report = read(directory / "metrics.json")
    if model_id == "ease":
        if not {"checkpoint/ease.json", "checkpoint/weights.npy"} <= files:
            raise ValueError("Incomplete EASE checkpoint")
        checkpoint = read(directory / "checkpoint/ease.json")
        if not isinstance(checkpoint, dict) or not checkpoint:
            raise ValueError("Invalid EASE checkpoint metadata")
        expected_hash = checkpoint.pop("checkpoint_hash", None)
        fingerprint = checkpoint.get("input_fingerprint")
        sizes = [row["diagnostics"].get("catalog_size") for row in report["by_k"].values()]
        if (
            expected_hash != canonical_hash(checkpoint)
            or checkpoint.get("version") != config["version"]
            or checkpoint.get("params") != config["model"]["params"]
            or checkpoint.get("sha256") != manifest["files"]["checkpoint/weights.npy"]
            or checkpoint.get("dtype") != "float64"
            or not isinstance(fingerprint, str)
            or not fullmatch(r"[0-9a-f]{64}", fingerprint)
            or not sizes
            or any(type(n) is not int or n <= 0 or n != sizes[0] for n in sizes)
            or checkpoint.get("shape") != [sizes[0], sizes[0]]
        ):
            raise ValueError("EASE checkpoint disagrees with validation run")
        read_ease_weights(directory / "checkpoint/weights.npy", sizes[0])
    expected = ModelArtifactMetadata(model_id, config["version"], data)
    if read(directory / "checkpoint/model_metadata.json") != asdict(expected):
        raise ValueError("Checkpoint metadata disagrees with validation config")
    timing = read(directory / "logs/timing.json")
    if (
        manifest["data"] != config["data"]
        or manifest["model_id"] != model_id
        or manifest["seed"] != config["seed"]
        or manifest["timing"] != timing
        or timing["recommendation_seconds"] != report["recommendation_seconds"]
        or any(
            not isfinite(timing[key]) or timing[key] < 0
            for key in ("fit_seconds", "recommendation_seconds", "evaluation_seconds")
        )
        or report["partition"] != "validation"
        or report["protocol_id"] != data.protocol_id
        or report["processed_fingerprint"] != data.processed_fingerprint
        or report["novelty_alpha"] != config["novelty_alpha"]
    ):
        raise ValueError("Inconsistent validation provenance")
    frame = pd.read_parquet(directory / "per_user.parquet")
    ks = config["protocol"]["k"]
    count = report["cohort"]["eligible_users"]
    if (
        count <= 0
        or set(report["by_k"]) != {str(k) for k in ks}
        or not {"user_id", "k", *METRICS} <= set(frame.columns)
        or frame.isna().any().any()
        or not all(pd.api.types.is_integer_dtype(frame[key]) for key in ("user_id", "k"))
        or set(frame.k) != set(ks)
        or frame.user_id.nunique() != count
        or len(frame) != count * len(ks)
        or frame.duplicated(["user_id", "k"]).any()
    ):
        raise ValueError("Incomplete or duplicate validation cohort")
    if model_id == "fpgrowth":
        _verify_no_rule_rate(report, count)
    for k in ks:
        row = report["by_k"][str(k)]
        diagnostics = row["diagnostics"]
        if diagnostics["k"] != k or any(
            diagnostics[key] != count for key in ("eligible_users", "users_evaluated")
        ):
            raise ValueError("Unexpected validation cutoff or cohort")
        subset = frame.loc[frame.k == k]
        for name in METRICS:
            values = subset[name]
            if (
                not pd.api.types.is_numeric_dtype(values)
                or not values.map(isfinite).all()
                or values.min() < 0
                or (name != "novelty" and values.max() > 1)
                or not isclose(values.mean(), row["macro"][name], rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError(f"Invalid validation {name}@{k}")
