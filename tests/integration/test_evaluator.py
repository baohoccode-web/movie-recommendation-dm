import json
import sys
from dataclasses import replace
from math import log2
from pathlib import Path

import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ModelArtifactMetadata
from movie_rec.data.preparation import build_bundles
from movie_rec.evaluation.__main__ import main
from movie_rec.evaluation.aggregation import aggregate_at_k
from movie_rec.evaluation.evaluator import evaluate
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.experiments import runner
from movie_rec.models.pop import MostPopular


@pytest.fixture
def data():
    def events(rows):
        return pd.DataFrame(
            rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64"
        )

    frames = {
        "train": events([(10, 100, 5, 1), (10, 200, 2, 2), (20, 300, 4, 2), (30, 400, 5, 3)]),
        "validation": events([(10, 400, 4, 4), (20, 100, 5, 4), (20, 400, 5, 5), (99, 100, 5, 5)]),
        "test": events([(10, 300, 4, 6)]),
    }
    movies = pd.DataFrame({"item_id": [100, 200, 300, 400], "title": "Toy", "genres": "Action"})
    train, parts = build_bundles(frames, movies, 4, [1, 3])
    meta = BundleMetadata(
        "toy",
        "toy-protocol",
        "toy-processed",
        "ml1m-prepared-v1",
        "d03-v1",
        "sorted-raw-id-v1",
        "source",
        "split",
        "users",
        "items",
    )

    def bind(bundle):
        return replace(
            bundle,
            metadata=meta,
            dataset_id=meta.dataset_id,
            protocol_id=meta.protocol_id,
            processed_fingerprint=meta.processed_fingerprint,
        )

    return bind(train), bind(parts["validation"]), bind(parts["test"])


def test_single_full_ranking_and_fallback_prefixes(data):
    train, val, _ = data
    calls = []

    class Partial:
        model_id = "partial"
        model_version = "1"
        model_metadata = ModelArtifactMetadata.from_train("partial", "1", train)

        def score(self, user_id, candidate_ids):
            calls.append((user_id, tuple(candidate_ids)))
            return {400: -1.0} if user_id == 10 else {}

    rows = evaluate(train, val, Partial(), ks=(1, 3))["by_k"]
    assert calls == [(10, (300, 400)), (20, (100, 200, 400))]
    assert rows[1]["macro"] == pytest.approx(
        {"precision": 1, "recall": 0.75, "ndcg": 1, "novelty": log2(7 / 2)}
    )
    assert rows[1]["diagnostics"]["user_fallback_rate"] == 0.5
    assert rows[3]["diagnostics"]["fallback_recommendation_count"] == 4
    assert rows[3]["diagnostics"]["candidate_score_coverage"] == 0.2
    assert rows[3]["diagnostics"]["catalog_coverage_before_fallback"] == 0.25
    assert rows[3]["diagnostics"]["catalog_coverage_after_fallback"] == 1
    assert rows[3]["macro"]["precision"] == 0.5


def test_baseline_novelty_and_lock(data):
    train, val, test = data
    pop = MostPopular()
    pop.fit(train)
    rows = evaluate(train, val, pop, ks=(1, 3), novelty_alpha=1)["by_k"]
    assert rows[1]["macro"]["ndcg"] == 0.5
    assert rows[1]["macro"]["novelty"] == pytest.approx(log2(7 / 2))
    assert rows[3]["per_user"][20]["novelty"] == pytest.approx((2 * log2(7 / 2) + log2(7)) / 3)
    with pytest.raises(ValueError, match="locked"):
        evaluate(train, test, pop)
    with pytest.raises(ValueError, match="alpha"):
        evaluate(train, val, pop, novelty_alpha=0)


@pytest.mark.parametrize("ks", [(), (5, 5), (0,), (True,)])
def test_invalid_cutoffs(data, ks):
    train, val, _ = data
    pop = MostPopular()
    pop.fit(train)
    with pytest.raises(ValueError):
        evaluate(train, val, pop, ks=ks)


def test_identity_and_alpha(data):
    train, val, _ = data
    pop = MostPopular()
    other = replace(train.metadata, processed_fingerprint="other")
    pop.fit(replace(train, metadata=other, processed_fingerprint="other"))
    with pytest.raises(ValueError, match="fingerprint"):
        evaluate(train, val, pop)
    pop.fit(train)
    with pytest.raises(ValueError, match="fingerprint"):
        evaluate(train, replace(val, metadata=other, processed_fingerprint="other"), pop)
    for alpha in (1e308, float("nan"), True, None):
        with pytest.raises(ValueError, match="alpha"):
            evaluate(train, val, pop, novelty_alpha=alpha)


def test_invalid_cohort(data):
    train, val, _ = data
    model = MostPopular()
    model.fit(train)
    one = recommend_with_fallback(train, val, model, 10, 3)
    for entries in ([], [one], [one, one]):
        with pytest.raises(ValueError):
            aggregate_at_k(entries, val, 3)
    with pytest.raises(ValueError, match="nonempty"):
        evaluate(train, replace(val, eligible_users=val.eligible_users[:0]), model)


def test_all_missing_and_order(data):
    train, val, _ = data

    class Missing(MostPopular):
        def score(self, user_id, candidate_ids):
            return {}

    pop = MostPopular()
    missing = Missing()
    pop.fit(train)
    missing.fit(train)
    rows = evaluate(train, val, missing, ks=(3, 1))["by_k"]
    baseline = evaluate(train, val, pop, ks=(1, 3))["by_k"]
    for k in rows:
        assert rows[k]["per_user"] == baseline[k]["per_user"]
        assert rows[k]["diagnostics"]["user_fallback_rate"] == 1
        assert rows[k]["diagnostics"]["candidate_score_coverage"] == 0


def prepared_manifest(protocol_id="warm_topk_v1"):
    primary, protocol, _ = runner.read_protocol(Path("."), protocol_id)
    return {
        "dataset_id": "ml1m",
        "protocol_id": protocol_id,
        "processed_fingerprint": "toy-processed",
        "positive_threshold": 4,
        "resolved_protocol": protocol,
        "cutoff_timestamps_utc": protocol["cutoff_timestamps_utc"],
        "config_hash": runner.canonical_hash(
            {
                "primary": primary,
                "resolved": protocol,
                "dataset": runner.read(Path("configs/datasets/ml1m.json")),
            }
        ),
    }


@pytest.mark.parametrize("protocol_id", ["warm_topk_v1", "warm_topk_dev70_v1"])
def test_protocol_matches_preparation(data, protocol_id, monkeypatch):
    train = data[0]
    meta = replace(train.metadata, dataset_id="ml1m", protocol_id=protocol_id)
    train = replace(train, metadata=meta, dataset_id="ml1m", protocol_id=protocol_id)
    manifest = prepared_manifest(protocol_id)
    config = runner.resolve(train, "pop", manifest)
    assert config["protocol"] == manifest["resolved_protocol"]
    for key, bad in [
        ("positive_threshold", 5),
        ("config_hash", "other"),
        ("cutoff_timestamps_utc", [1, 2]),
        ("resolved_protocol", {}),
        ("processed_fingerprint", "other"),
    ]:
        with pytest.raises(ValueError, match="D03"):
            runner.resolve(train, "pop", {**manifest, key: bad})
    with pytest.raises(ValueError, match="D03"):
        runner.resolve(replace(train, threshold=5), "pop", manifest)
    primary, protocol, hashes = runner.read_protocol(Path("."), protocol_id)
    for change in ({"positive_rating_threshold": 5}, {"exclude_prior_rated": False}):
        modified = {**protocol, **change}
        monkeypatch.setattr(
            runner, "read_protocol", lambda *_, current=modified: (primary, current, hashes)
        )
        with pytest.raises(ValueError, match="D03"):
            runner.resolve(train, "pop", prepared_manifest(protocol_id))


def test_runner_and_cli(data, tmp_path, monkeypatch, capsys):
    train, val, test = data

    def bind(bundle):
        meta = replace(bundle.metadata, dataset_id="ml1m", protocol_id="warm_topk_v1")
        return replace(
            bundle, metadata=meta, dataset_id=meta.dataset_id, protocol_id=meta.protocol_id
        )

    monkeypatch.setattr(runner, "load_train_bundle", lambda path: bind(train))
    monkeypatch.setattr(runner, "read_manifest", lambda path: prepared_manifest())
    calls = []

    def load(path, partition):
        calls.append(partition)
        return bind({"validation": val, "test": test}[partition])

    monkeypatch.setattr(runner, "load_evaluation_bundle", load)
    original = runner.run
    monkeypatch.setattr(
        "movie_rec.evaluation.__main__.run",
        lambda *args, **kw: original(*args, root=tmp_path, **kw),
    )
    monkeypatch.setattr(sys, "argv", ["evaluation", "toy"])
    main()
    output = json.loads(capsys.readouterr().out)
    directory = Path(output["run"])
    assert "per_user" not in output["metrics"]["by_k"]["5"]
    frame = pd.read_parquet(directory / "per_user.parquet")
    assert len(frame) == 6
    assert frame[frame.k == 10].ndcg.mean() == pytest.approx(
        output["metrics"]["by_k"]["10"]["macro"]["ndcg"]
    )
    repeat = original(tmp_path, root=tmp_path)
    assert repeat != directory
    assert runner.read(repeat / "metrics.json")["by_k"] == output["metrics"]["by_k"]
    with pytest.raises(FileNotFoundError):
        original(tmp_path, root=tmp_path, frozen=directory)
    runner.freeze(directory)
    with pytest.raises(FileExistsError):
        runner.freeze(directory)
    config = runner.read(directory / "config.json")
    with pytest.raises(ValueError, match="Frozen"):
        runner.verify_frozen(directory, {**config, "seed": 123}, runner.environment())
    assert calls == ["validation", "validation"]
    result = original(tmp_path, root=tmp_path, frozen=directory)
    assert runner.read(result / "metrics.json")["by_k"]["5"]["macro"]["recall"] == 1
    with pytest.raises(FileExistsError):
        original(tmp_path, root=tmp_path, frozen=directory)
    for changed in (
        {**config, "seed": 42},
        {**config, "version": "2"},
        {**config, "model": {**config["model"], "params": {"weight": 2}}},
    ):
        assert runner.experiment_hash(config) != runner.experiment_hash(changed)
    original_read = runner.read

    def approved(path):
        obj = original_read(path)
        return {**obj, "status": "approved"} if path.name == "pop.json" else obj

    monkeypatch.setattr(runner, "read", approved)
    revised = original(tmp_path, root=tmp_path)
    runner.freeze(revised)
    old = runner.read(directory / "manifest.json")
    new = runner.read(revised / "manifest.json")
    assert old["config_hash"] != new["config_hash"]
    assert old["experiment_hash"] == new["experiment_hash"]
    with pytest.raises(FileExistsError):
        original(tmp_path, root=tmp_path, frozen=revised)
    monkeypatch.setattr(runner, "read", original_read)
    (directory / "checkpoint" / "pop_counts.json").write_text("{}")
    with pytest.raises(ValueError, match="intact"):
        original(tmp_path, root=tmp_path, frozen=directory)
    assert calls == ["validation", "validation", "test", "validation"]
