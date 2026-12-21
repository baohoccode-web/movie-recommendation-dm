"""Check the contents of validation runs independently of their file inventory."""

from dataclasses import asdict
from math import isclose, isfinite
from pathlib import Path

import pandas as pd

from movie_rec.contracts import BundleMetadata, ModelArtifactMetadata
from movie_rec.experiments.artifacts import read

METRICS = ("precision", "recall", "ndcg", "novelty")
REQUIRED = {
    "config.json",
    "metrics.json",
    "per_user.parquet",
    "logs/timing.json",
    "checkpoint/model_metadata.json",
}


def verify_evidence(directory: Path, manifest: dict, config: dict) -> None:
    files = set(manifest["files"])
    model_id = config["model"]["id"]
    if not REQUIRED <= files or (model_id == "pop" and "checkpoint/pop_counts.json" not in files):
        raise ValueError("Incomplete validation evidence")
    data = BundleMetadata(**config["data"])
    expected = ModelArtifactMetadata(model_id, config["version"], data)
    if read(directory / "checkpoint/model_metadata.json") != asdict(expected):
        raise ValueError("Checkpoint metadata disagrees with validation config")
    report = read(directory / "metrics.json")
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
