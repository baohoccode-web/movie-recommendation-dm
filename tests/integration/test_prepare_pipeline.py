import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pytest

from movie_rec.data import acquisition
from movie_rec.data.prepare import PRIMARY, prepare_dataset
from movie_rec.data.prepared_io import (
    PreparedDataError,
    load_evaluation_partition,
    load_train_bundle,
    read_manifest,
    verify_prepared,
)
from movie_rec.data.validation import validate_dataset


@pytest.fixture
def synthetic_project(tmp_path, monkeypatch):
    source = tmp_path / "toy.zip"
    start = 978300760
    rows = [(1, 1, 5), (2, 2, 4), (1, 3, 2), (2, 4, 5), (1, 2, 4), (3, 1, 5), (2, 1, 4), (1, 4, 5)]
    with ZipFile(source, "w") as zipped:
        zipped.writestr(
            "ml-1m/ratings.dat",
            "".join(f"{u}::{i}::{r}::{start + n}\n" for n, (u, i, r) in enumerate(rows)),
        )
        zipped.writestr(
            "ml-1m/movies.dat",
            "1::A (2000)::Action|Drama\n2::B (2000)::Comedy\n3::C (2000)::Action\n4::D (2000)::Drama\n",
        )
        zipped.writestr(
            "ml-1m/users.dat", "1::F::25::0::00123\n2::M::35::1::00000\n3::F::18::0::00234\n"
        )
        zipped.writestr("ml-1m/README", "Synthetic fixture")
    config = tmp_path / "configs/datasets/ml1m.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps({"id": "ml1m", "source": source.as_uri(), "raw_dir": "data/raw/ml1m"}),
        encoding="utf-8",
    )
    protocol = tmp_path / f"configs/protocols/{PRIMARY}.json"
    protocol.parent.mkdir()
    spec = {
        "id": PRIMARY,
        "status": "approved_for_d03",
        "split": "global_temporal",
        "fractions": [0.5, 0.25, 0.25],
        "cutoff_timestamps_utc": [start + 3, start + 5],
        "tie_policy": "earlier_partition",
        "candidate_catalog": "all_train_observed_items",
        "population": "warm_returning_users",
        "positive_rating_threshold": 4,
        "exclude_prior_rated": True,
        "k": [1, 2],
    }
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(acquisition, "_validate_release", validate_dataset)
    monkeypatch.setattr(acquisition, "PUBLISHED_MD5", hashlib.md5(source.read_bytes()).hexdigest())
    manifest = acquisition.acquire_dataset(config, tmp_path)
    audit = {
        "source_archive_sha256": manifest["files"]["ml-1m.zip"]["sha256"],
        "protocol_snapshot": spec,
        "fixed_boundaries": [{"timestamp": start + 3}, {"timestamp": start + 5}],
        "global_validation": {
            "train_events": 4,
            "train_users": 2,
            "train_catalog_items": 4,
            "train_positive_users": 2,
            "partition_events": 2,
            "partition_users": 2,
            "cold_users_vs_train": 1,
            "cold_items_vs_train": 0,
            "eligible_users": 1,
            "eligible_relevant_pairs": 1,
            "total_candidate_scores": 2,
        },
        "fixed_test_feasibility_audit_only": {
            "partition_events": 2,
            "partition_users": 2,
            "cold_users_vs_train": 0,
            "cold_items_vs_train": 0,
            "eligible_users": 2,
            "eligible_relevant_pairs": 2,
            "total_candidate_scores": 3,
        },
    }
    (tmp_path / "reports").mkdir()
    summary = tmp_path / "reports/d02_ml1m_summary.json"
    summary.write_text(
        json.dumps(
            {
                "source_files": manifest["files"],
                "development_train": {
                    "thresholds": [
                        {
                            "threshold": 4,
                            "positive_pairs": 3,
                            "items_without_positives": 1,
                            "users_without_positives": 0,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    audit["eda_summary_sha256"] = acquisition.sha256(summary)
    (tmp_path / "reports/d02_protocol_readiness.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text("synthetic fixture lock fingerprint", encoding="utf-8")
    return tmp_path, protocol, spec, manifest


def test_verified_source_to_artifact_roundtrip_and_reproducibility(synthetic_project):
    root, _, _, source = synthetic_project
    raw = root / "data/raw/ml1m"
    before = {path.name: acquisition.sha256(path) for path in raw.iterdir()}
    first = prepare_dataset(root)
    directory = root / "data/processed/ml1m" / PRIMARY
    second = prepare_dataset(root)
    assert not first["reused_existing_bundle"] and second["reused_existing_bundle"]
    assert first["manifest"] == second["manifest"] == verify_prepared(directory)
    assert first["manifest"]["source_files"] == source["files"]
    independent = prepare_dataset(root, output_root=root / "reproduced")
    assert (
        independent["manifest"]["processed_fingerprint"]
        == first["manifest"]["processed_fingerprint"]
    )
    assert independent["manifest"]["artifacts"] == first["manifest"]["artifacts"]
    train = load_train_bundle(directory)
    validation = load_evaluation_partition(directory, "validation")
    test = load_evaluation_partition(directory, "test")
    assert train.explicit.nnz == 4 and train.positive.nnz == 3
    assert (
        train.processed_fingerprint
        == validation.processed_fingerprint
        == test.processed_fingerprint
    )
    np.testing.assert_array_equal(train.mapping.users.raw_ids, [1, 2])
    np.testing.assert_array_equal(validation.eligible_users, [0])
    np.testing.assert_array_equal(test.eligible_users, [0, 1])
    np.testing.assert_array_equal(test.candidate_indices(0), [3])
    assert {path.name: acquisition.sha256(path) for path in raw.iterdir()} == before


def test_corruption_and_incompatible_rebuild_keep_existing_data(synthetic_project):
    root, protocol, spec, _ = synthetic_project
    prepare_dataset(root)
    directory = root / "data/processed/ml1m" / PRIMARY
    original_manifest = (directory / "manifest.json").read_bytes()
    protocol.write_text(
        json.dumps({**spec, "review_note": "different configuration"}), encoding="utf-8"
    )
    with pytest.raises(PreparedDataError, match="incompatible"):
        prepare_dataset(root)
    assert (directory / "manifest.json").read_bytes() == original_manifest
    test_labels = directory / "evaluation/test/ratings.npz"
    test_labels.unlink()
    assert (
        len(load_train_bundle(directory).ratings) == 4
    )  # Train loader never opens held-out labels.
    with pytest.raises(PreparedDataError, match="Missing or corrupt"):
        load_evaluation_partition(directory, "test")
    with pytest.raises(PreparedDataError, match="Missing or corrupt"):
        verify_prepared(directory)
    manifest = json.loads(original_manifest)
    manifest["positive_threshold"] = 1
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PreparedDataError, match="fingerprint mismatch"):
        read_manifest(directory)
