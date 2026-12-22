"""D03 CLI: build and verify the approved MovieLens 1M data bundles."""

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from movie_rec.data.acquisition import AcquisitionError, sha256
from movie_rec.data.eda import load_verified_data
from movie_rec.data.preparation import build_bundles, normalize_movies, prepare_partitions
from movie_rec.data.prepared_io import (
    PreparedDataError,
    canonical_hash,
    load_evaluation_partition,
    load_train_bundle,
    write_prepared,
)

PRIMARY = "warm_topk_v1"
SENSITIVITY = "warm_topk_dev70_v1"


def read_protocol(root: Path, protocol_id: str) -> tuple[dict, dict, dict]:
    if protocol_id not in {PRIMARY, SENSITIVITY}:
        raise PreparedDataError("Unsupported protocol ID.")
    primary_path = root / f"configs/protocols/{PRIMARY}.json"
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    if primary["id"] != PRIMARY or primary["status"] != "approved_for_d03":
        raise PreparedDataError("Primary protocol is not the approved D03 configuration.")
    for key, expected in {
        "tie_policy": "earlier_partition",
        "candidate_catalog": "all_train_observed_items",
        "population": "warm_returning_users",
    }.items():
        _assert_equal(f"approved design {key}", primary[key], expected)
    hashes = {PRIMARY: sha256(primary_path)}
    if protocol_id == PRIMARY:
        return primary, primary, hashes
    sensitivity_path = root / f"configs/protocols/{SENSITIVITY}.json"
    sensitivity = json.loads(sensitivity_path.read_text(encoding="utf-8"))
    if (
        sensitivity["id"] != SENSITIVITY
        or sensitivity["primary_protocol_id"] != PRIMARY
        or sensitivity["status"] != "approved_development_sensitivity"
        or sensitivity["train_fraction_of_development"] != [7, 9]
    ):
        raise PreparedDataError("Sensitivity protocol is incompatible with approved primary.")
    resolved = {key: value for key, value in primary.items() if key != "fractions"}
    resolved.update(sensitivity)
    hashes[SENSITIVITY] = sha256(sensitivity_path)
    return primary, resolved, hashes


def _assert_equal(label: str, actual, expected) -> None:
    if actual != expected:
        raise PreparedDataError(
            f"D03 audit mismatch for {label}: computed {actual}, expected {expected}."
        )


def _check_audit(
    root: Path,
    source: dict,
    primary: dict,
    protocol: dict,
    partitions: dict,
    boundaries: list[dict],
    train,
    evaluation: dict,
) -> dict:
    audit_path = root / "reports/d02_protocol_readiness.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    summary_path = root / "reports/d02_ml1m_summary.json"
    summary_sha256 = sha256(summary_path)
    _assert_equal("D02 summary checksum", summary_sha256, audit["eda_summary_sha256"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_equal("D02 source files", source["files"], summary["source_files"])
    _assert_equal(
        "D02 source archive SHA-256",
        source["files"]["ml-1m.zip"]["sha256"],
        audit["source_archive_sha256"],
    )
    for key, value in audit["protocol_snapshot"].items():
        if key != "status":
            _assert_equal(f"protocol {key}", primary[key], value)
    _assert_equal(
        "approved primary boundaries",
        primary["cutoff_timestamps_utc"],
        [b["timestamp"] for b in audit["fixed_boundaries"]],
    )
    if protocol["id"] == PRIMARY:
        base = audit["global_validation"]
        expected = {"validation": base, "test": audit["fixed_test_feasibility_audit_only"]}
        _assert_equal(
            "calculated primary boundaries",
            [b["timestamp"] for b in boundaries],
            primary["cutoff_timestamps_utc"],
        )
        _assert_equal(
            "primary split counts",
            [len(x) for x in partitions.values()],
            [base["train_events"], base["partition_events"], expected["test"]["partition_events"]],
        )
        threshold_row = next(
            row
            for row in summary["development_train"]["thresholds"]
            if row["threshold"] == train.threshold
        )
        _assert_equal(
            "D02 train positive pairs", int(train.positive.nnz), threshold_row["positive_pairs"]
        )
        _assert_equal(
            "D02 zero-positive train items",
            int((train.activity["item_positive_count"] == 0).sum()),
            threshold_row["items_without_positives"],
        )
        _assert_equal(
            "D02 zero-positive train users",
            int((train.activity["user_positive_count"] == 0).sum()),
            threshold_row["users_without_positives"],
        )
    else:
        base = next(
            row
            for row in audit["development_only_cutoff_sensitivity"]
            if row["nominal_train_percent_of_original_90_percent_horizon"] == 70
        )
        expected = {"validation": base}
        _assert_equal(
            "sensitivity boundaries",
            [b["timestamp"] for b in boundaries],
            [base["cutoff_timestamp"], audit["fixed_boundaries"][1]["timestamp"]],
        )
        _assert_equal(
            "sensitivity split counts",
            [len(x) for x in partitions.values()],
            [base["train_events"], base["partition_events"]],
        )
        _assert_equal(
            "development horizon",
            sum(len(x) for x in partitions.values()),
            audit["development_events"],
        )
        _assert_equal("sensitivity contains no test partition", set(evaluation), {"validation"})
    _assert_equal("train users", len(train.mapping.users), base["train_users"])
    _assert_equal("train items", len(train.mapping.items), base["train_catalog_items"])
    _assert_equal(
        "positive train users",
        int((train.activity["user_positive_count"] > 0).sum()),
        base["train_positive_users"],
    )
    for name, reference in expected.items():
        stats = evaluation[name].statistics
        for key in (
            "partition_events",
            "partition_users",
            "cold_users_vs_train",
            "cold_items_vs_train",
            "eligible_users",
            "eligible_relevant_pairs",
            "total_candidate_scores",
        ):
            _assert_equal(f"{name} {key}", stats[key], reference[key])
    return {
        "status": "pass",
        "reference_sha256": sha256(audit_path),
        "eda_summary_sha256": summary_sha256,
        "cutoff_and_partition_counts_match": True,
        "train_catalog_and_positive_users_match": True,
        "eligibility_relevance_candidate_counts_match": True,
    }


def prepare_dataset(
    root: Path, protocol_id: str = PRIMARY, output_root: Path | None = None
) -> dict:
    root = root.resolve()
    start = perf_counter()
    primary, protocol, protocol_hashes = read_protocol(root, protocol_id)
    ratings, movies, users, source = load_verified_data(root)
    loaded = perf_counter()
    partitions, boundaries = prepare_partitions(ratings, primary, protocol)
    train, evaluation = build_bundles(
        partitions, movies, protocol["positive_rating_threshold"], protocol["k"]
    )
    _assert_equal("explicit observations", int(train.explicit.nnz), len(train.ratings))
    _assert_equal("observed interactions", int(train.observed.nnz), len(train.ratings))
    _assert_equal(
        "positive interactions",
        int(train.positive.nnz),
        int((train.ratings.rating >= train.threshold).sum()),
    )
    rows, columns = train.ratings.user_index, train.ratings.item_index
    _assert_equal(
        "explicit rating values preserved",
        bool(
            np.array_equal(np.asarray(train.explicit[rows, columns]).ravel(), train.ratings.rating)
        ),
        True,
    )
    for name, partition in evaluation.items():
        events = partition.ratings
        known = ~(events.unknown_user | events.unknown_item)
        if known.any():
            _assert_equal(
                f"{name} edges absent from train",
                int(
                    np.count_nonzero(
                        np.asarray(
                            train.observed[events.user_index[known], events.item_index[known]]
                        )
                    )
                ),
                0,
            )
    audit_validation = _check_audit(
        root, source, primary, protocol, partitions, boundaries, train, evaluation
    )
    prepared = perf_counter()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, cwd=root, capture_output=True, text=True
    )
    config_hashes = {
        "dataset": sha256(root / "configs/datasets/ml1m.json"),
        "protocols": protocol_hashes,
    }
    source_dir = Path(__file__).parent
    provenance = {
        "dataset_id": source["dataset_id"],
        "source_fingerprint": canonical_hash(source["files"]),
        "source_files": source["files"],
        "source_validation_version": source["validation_version"],
        "full_dataset_records": len(ratings),
        "protocol_id": protocol_id,
        "resolved_protocol": protocol,
        "config_hashes": config_hashes,
        "config_hash": canonical_hash(
            {
                "primary": primary,
                "resolved": protocol,
                "dataset": json.loads(
                    (root / "configs/datasets/ml1m.json").read_text(encoding="utf-8")
                ),
            }
        ),
        "cutoff_timestamps_utc": [row["timestamp"] for row in boundaries],
        "boundaries": boundaries,
        "code_base_revision": revision.stdout.strip() or None,
        "source_code_sha256": {
            name: sha256(source_dir / name)
            for name in (
                "acquisition.py",
                "validation.py",
                "eda.py",
                "eda_temporal.py",
                "eda_readiness.py",
                "eda_math_audit.py",
                "preparation.py",
                "prepared_io.py",
                "prepare.py",
            )
        },
        "dependency_lock_sha256": sha256(root / "uv.lock"),
        "dependencies": {package: version(package) for package in ("numpy", "pandas", "scipy")},
        "validation": {
            "d01_valid": source["validation"]["valid"],
            "d01_archive_and_files_verified": True,
            "complete_unique_chronological_partitions": True,
            "timestamp_ties_preserved": True,
            "train_mappings_only": True,
            "held_out_pairs_absent_from_train_matrices": True,
            "explicit_rating_values_preserved": True,
            "independent_cohort_audit": audit_validation,
        },
    }
    output_root = (root / "data/processed") if output_root is None else output_root.resolve()
    if source["dataset_id"] != "ml1m":
        raise PreparedDataError("Only the approved MovieLens 1M dataset is supported.")
    target = output_root / source["dataset_id"] / protocol_id
    manifest, reused = write_prepared(
        target,
        train,
        evaluation,
        normalize_movies(movies),
        np.sort(users.to_numpy(dtype=np.int64)),
        provenance,
    )
    # Check the public train and evaluator readers on the stored artifact set.
    restored = load_train_bundle(target)
    _assert_equal(
        "roundtrip train observations", int(restored.observed.nnz), int(train.observed.nnz)
    )
    _assert_equal("roundtrip train positives", int(restored.positive.nnz), int(train.positive.nnz))
    for name, partition in evaluation.items():
        restored_partition = load_evaluation_partition(target, name)
        _assert_equal(
            f"roundtrip {name} relevant",
            int(restored_partition.relevant.nnz),
            int(partition.relevant.nnz),
        )
        _assert_equal(
            f"roundtrip {name} eligible",
            len(restored_partition.eligible_users),
            len(partition.eligible_users),
        )
    elapsed = perf_counter()
    return {
        "manifest": manifest,
        "reused_existing_bundle": reused,
        "storage_bytes": sum(info["bytes"] for info in manifest["artifacts"].values())
        + (target / "manifest.json").stat().st_size,
        "timing_seconds": {
            "verify_and_load": round(loaded - start, 3),
            "prepare_and_audit": round(prepared - loaded, 3),
            "save_verify_roundtrip": round(elapsed - prepared, 3),
            "total": round(elapsed - start, 3),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", choices=[PRIMARY, SENSITIVITY], default=PRIMARY)
    parser.add_argument("--output-root", type=Path, help="Default: <project-root>/data/processed")
    parser.add_argument("--report", type=Path, help="Optional aggregate JSON report path")
    args = parser.parse_args()
    try:
        result = prepare_dataset(args.project_root, args.protocol, args.output_root)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (AcquisitionError, OSError, KeyError, ValueError, TypeError) as exc:
        print(f"D03: {exc}", file=sys.stderr)
        return 1
    manifest = result["manifest"]
    print(
        json.dumps(
            {
                "protocol": manifest["protocol_id"],
                "fingerprint": manifest["processed_fingerprint"],
                "partitions": {
                    name: p["records"] for name, p in manifest["partition_counts"].items()
                },
                "eligible_users": {
                    name: p["eligible_users"] for name, p in manifest["evaluation"].items()
                },
                "train_statistics": manifest["train_statistics"],
                "timing_seconds": result["timing_seconds"],
                "storage_bytes": result["storage_bytes"],
                "reused_existing_bundle": result["reused_existing_bundle"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
