"""EASE math, D04 scoring and persistence on synthetic train bundles."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from movie_rec.contracts import BundleMetadata, ContractError, UnknownEntityError
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMapping, IndexMappings, build_bundles
from movie_rec.data.prepared_io import canonical_hash
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.ease import EASE


@pytest.fixture
def bundles():
    return make_bundles()


def make_bundles(extra_rows=()):
    def events(rows):
        return pd.DataFrame(
            rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64"
        )

    frames = {
        "train": events(
            [
                (101, 10, 5, 1),
                (101, 20, 4, 1),
                (202, 10, 5, 1),
                (202, 30, 5, 1),
                (303, 30, 4, 1),
                (303, 10, 2, 1),
                (404, 40, 5, 1),
                (505, 50, 1, 1),
                *extra_rows,
            ]
        ),
        "validation": events([(303, 20, 5, 2)]),
        "test": events([(303, 40, 5, 3)]),
    }
    movies = pd.DataFrame(
        {"item_id": sorted(frames["train"].item_id.unique()), "title": "Toy", "genres": "Action"}
    )
    train, parts = build_bundles(frames, movies, 4, [3])
    meta = BundleMetadata(
        "toy", "warm", "data", "schema", "prep", "sorted", "source", "split", "users", "items"
    )

    def bind(bundle):
        return replace(
            bundle,
            metadata=meta,
            dataset_id=meta.dataset_id,
            protocol_id=meta.protocol_id,
            processed_fingerprint=meta.processed_fingerprint,
        )

    return bind(train), bind(parts["validation"])


def with_history(train, x):
    users, items = x.shape
    return replace(
        train,
        positive=csr_matrix(x, dtype=np.uint8),
        activity={"item_positive_count": x.sum(axis=0, dtype=np.int64)},
        mapping=IndexMappings(IndexMapping(np.arange(users)), IndexMapping(np.arange(items))),
    )


def ridge(x, penalty):
    """Fit independent regressions by augmented least squares, excluding the target."""
    size = x.shape[1]
    weights = np.zeros((size, size))
    for j in range(size):
        keep = np.arange(size) != j
        design = np.vstack([x[:, keep], np.sqrt(penalty) * np.eye(size - 1)])
        response = np.r_[x[:, j], np.zeros(size - 1)]
        weights[keep, j] = np.linalg.lstsq(design, response, rcond=None)[0]
    return weights


@pytest.mark.parametrize("penalty", [1, 100, 500, 1000])
def test_ridge_oracle_and_permutation(bundles, tmp_path, penalty):
    rng = np.random.default_rng(404)
    x = (rng.random((20, 8)) < 0.25).astype(float)
    x[:, 0] = 0
    x[:, 2] = x[:, 1]
    expected = ridge(x, penalty)
    for n, order in enumerate([np.arange(8), rng.permutation(8)]):
        train = with_history(bundles[0], x[:, order])
        model = EASE(**{"lambda": penalty})
        model.fit(train)
        path = tmp_path / str(n)
        model.save(path)
        weights = np.load(path / "weights.npy", allow_pickle=False)
        assert weights.dtype == np.float64 and not weights.diagonal().any()
        np.testing.assert_allclose(weights, expected[np.ix_(order, order)], atol=1e-12, rtol=1e-10)
        for u, row in enumerate(x):
            scores = model.score(u, range(8))
            values = (row @ expected)[order]
            oracle = {j: values[j] for j in range(8) if row.any() and train.popularity[j]}
            assert scores == pytest.approx(oracle, abs=1e-12, rel=1e-10)


def test_hand_example_crosses_block_boundary(bundles, tmp_path):
    x = np.zeros((2, 259))
    x[:, [0, 256, 258]] = [[1, 1, 0], [1, 0, 1]]
    model = EASE(**{"lambda": 1})
    model.fit(with_history(bundles[0], x))
    model.save(tmp_path)
    weights = np.load(tmp_path / "weights.npy")
    np.testing.assert_allclose(
        weights[np.ix_([0, 256, 258], [0, 256, 258])],
        [[0, 0.4, 0.4], [0.5, 0, -0.2], [0.5, -0.2, 0]],
        atol=1e-12,
    )
    assert model.score(0, [258]) == pytest.approx({258: 0.2})


def test_overflow_and_regularization_rounding(bundles):
    train = with_history(bundles[0], np.ones((300, 2)))
    model = EASE(**{"lambda": 1})
    model.fit(train)
    assert model.score(0, [1]) == pytest.approx({1: 300 / 301})
    with pytest.raises(ValueError, match="diagonal"):
        EASE(**{"lambda": 1e-50}).fit(train)


def test_negative_zero_missing_and_low_rating_prior(bundles):
    train, validation = bundles
    model = EASE(**{"lambda": 1})
    model.fit(train)
    assert not model.capabilities.supports_zero_positive_items
    assert model.score(303, [50, 40, 20]) == pytest.approx({40: 0, 20: -1 / 8})
    assert model.score(505, [20]) == {}
    assert model.score(303, []) == {}
    assert validation.candidate_ids(303) == (20, 40, 50)
    result = recommend_with_fallback(train, validation, model, 303, 3)
    assert result.model_items == (40, 20)
    assert result.fallback_items == (50,)


@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan, True, "500", None])
def test_invalid_lambda(value):
    with pytest.raises((ValueError, TypeError)):
        EASE(**{"lambda": value})


def test_config_and_checkpoint_roundtrip(bundles, tmp_path):
    train, val = bundles
    config = json.loads(Path("configs/models/ease.json").read_text(encoding="utf-8"))
    baseline = EASE(**config["params"])
    assert baseline.regularization == EASE().regularization == 500
    with pytest.raises(TypeError):
        EASE(lamdba=100)
    baseline.fit(train)
    model = EASE(**{"lambda": 100})
    model.fit(train)
    assert model.score(303, [20]) != baseline.score(303, [20])
    model.save(tmp_path)
    with pytest.raises(FileExistsError):
        model.save(tmp_path)
    loaded = EASE.load(tmp_path, train)
    assert loaded.regularization == 100
    assert loaded.model_metadata == model.model_metadata
    assert loaded.score(303, [40, 20]) == model.score(303, [20, 40])
    assert recommend_with_fallback(train, val, loaded, 303, 5) == recommend_with_fallback(
        train, val, model, 303, 5
    )


def test_state_and_raw_ids(bundles, tmp_path):
    train, _ = bundles
    model = EASE()
    with pytest.raises(ContractError):
        model.score(101, [])
    with pytest.raises(ContractError):
        model.save(tmp_path)
    model.fit(train)
    for user, items in [(999, []), (505, [999])]:
        with pytest.raises(UnknownEntityError):
            model.score(user, items)
    with pytest.raises(TypeError):
        model.score(303, [10, True])
    scores = model.score(303, [20])
    train.positive.data[:] = 0
    with pytest.raises(ContractError):
        model.fit(train)
    assert model.score(303, [20]) == scores


@pytest.mark.parametrize("damage", ["dtype", "shape", "nan", "diagonal", "checksum", "missing"])
def test_invalid_weights(bundles, tmp_path, damage):
    train, _ = bundles
    model = EASE()
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "weights.npy"
    weights = np.load(path)
    if damage == "missing":
        path.unlink()
    elif damage == "checksum":
        path.write_bytes(b"truncated")
    else:
        if damage == "dtype":
            weights = weights.astype(np.float32)
        elif damage == "shape":
            weights = weights[:-1]
        elif damage == "nan":
            weights[0, 1] = np.nan
        else:
            weights[0, 0] = 1
        np.save(path, weights)
        sidecar = tmp_path / "ease.json"
        config = json.loads(sidecar.read_text(encoding="utf-8"))
        config["sha256"] = sha256(path)
        config.pop("checkpoint_hash")
        config["checkpoint_hash"] = canonical_hash(config)
        sidecar.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError):
        EASE.load(tmp_path, train)


def test_reject_wrong_train_and_version(bundles, tmp_path):
    train, _ = bundles
    model = EASE()
    model.fit(train)
    model.save(tmp_path)
    with pytest.raises(ContractError, match="fingerprint"):
        wrong = replace(train.metadata, train_split_fingerprint="x")
        EASE.load(tmp_path, replace(train, metadata=wrong))
    with pytest.raises(ContractError):
        EASE.load(tmp_path, replace(train, positive=train.positive[[1, 0, 2, 3, 4]]))
    path = tmp_path / "ease.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["version"] = "2"
    config.pop("checkpoint_hash")
    config["checkpoint_hash"] = canonical_hash(config)
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError):
        EASE.load(tmp_path, train)


def test_solver_failure_preserves_previous_fit(bundles, monkeypatch):
    train, _ = bundles
    model = EASE()
    model.fit(train)
    scores = model.score(303, [20])

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr("movie_rec.models.ease.cho_factor", fail)
    with pytest.raises(ValueError, match="Cholesky"):
        model.fit(train)
    assert model.score(303, [20]) == scores


def test_retry_after_interrupted_save(bundles, tmp_path, monkeypatch):
    train, _ = bundles
    model = EASE()
    model.fit(train)

    def fail(stream, *args, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            model.save(tmp_path)
    assert not list(tmp_path.iterdir())
    model.save(tmp_path)
    assert EASE.load(tmp_path, train).score(303, [20]) == model.score(303, [20])


def test_tied_scores_and_bad_popularity(bundles):
    train, _ = bundles
    model = EASE()
    with pytest.raises(ContractError, match="popularity"):
        model.fit(replace(train, activity={"item_positive_count": train.popularity + 1}))
    model.fit(train)
    assert model.score(404, [30, 10]) == {30: 0, 10: 0}


@pytest.mark.parametrize("damage", ["lambda", "missing", "wrong", "swap"])
def test_checkpoint_binds_penalty_to_weights(bundles, tmp_path, damage):
    train, _ = bundles
    model = EASE()
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "ease.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if damage == "lambda":
        config["params"]["lambda"] = 100
    elif damage == "missing":
        del config["checkpoint_hash"]
    elif damage == "wrong":
        config["checkpoint_hash"] = "0" * 64
    else:
        other = EASE(**{"lambda": 100})
        other.fit(train)
        other.save(tmp_path / "other")
        path.write_bytes((tmp_path / "other/ease.json").read_bytes())
    if damage != "swap":
        path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError, match="checkpoint"):
        EASE.load(tmp_path, train)


def test_mixed_integer_ids(bundles):
    model = EASE()
    model.fit(bundles[0])
    expected = model.score(303, [20, 40])
    assert model.score(np.uint64(303), [np.uint64(20), 40]) == expected
    assert model.score(np.int32(303), [np.int64(40), np.uint64(20)]) == expected
    for invalid in [2**63, -(2**63) - 1, np.uint64(2**63)]:
        with pytest.raises(ValueError):
            model.score(303, [invalid])
        with pytest.raises(ValueError):
            model.score(invalid, [])
    for invalid in [False, np.bool_(True), 20.0]:
        with pytest.raises(TypeError):
            model.score(303, [invalid])


def test_exact_ties_before_negative_and_fallback():
    train, validation = make_bundles([(606, 60, 5, 1)])
    model = EASE(**{"lambda": 1})
    model.fit(train)
    assert model.score(303, [60, 50, 40, 20]) == pytest.approx({60: 0, 40: 0, 20: -1 / 8})
    result = recommend_with_fallback(train, validation, model, 303, 4)
    assert result.model_items == (40, 60, 20)
    assert result.fallback_items == (50,)


@pytest.mark.parametrize("name", ["ease.json", "model_metadata.json"])
def test_retry_after_interrupted_json(bundles, tmp_path, monkeypatch, name):
    train, _ = bundles
    model = EASE()
    model.fit(train)
    dump = json.dump

    def interrupt(obj, fp, **kwargs):
        if Path(fp.name).name == name:
            fp.write("{")
            raise OSError("interrupted")
        return dump(obj, fp, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            model.save(tmp_path)
    assert not list(tmp_path.iterdir())
    model.save(tmp_path)
    assert EASE.load(tmp_path, train).regularization == 500
