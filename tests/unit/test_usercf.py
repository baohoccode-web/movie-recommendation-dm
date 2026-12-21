import json
from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from movie_rec.contracts import BundleMetadata, ContractError, UnknownEntityError
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMapping, IndexMappings, build_bundles
from movie_rec.data.prepared_io import canonical_hash
from movie_rec.evaluation.ranking import rank_candidates
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.usercf import UserCF


def test_pilot_config():
    config = json.loads(Path("configs/models/usercf.json").read_text(encoding="utf-8"))
    model = UserCF(**config["params"])
    assert config["id"] == model.model_id == "usercf"
    assert model.model_version == "1"
    assert (model.neighborhood_size, model.shrinkage, model.min_support, model.block_size) == (
        50, 10.0, 1, 256,
    )


@pytest.mark.parametrize("name", ["neighborhood_size", "min_support", "block_size"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, np.bool_(True), "4", np.inf, np.nan])
def test_invalid_integer_parameters(name, value):
    with pytest.raises((ValueError, TypeError)):
        UserCF(**{name: value})


@pytest.mark.parametrize("value", [-1, np.inf, -np.inf, np.nan, True, "1", 10**1000])
def test_invalid_shrinkage(value):
    with pytest.raises((ValueError, TypeError)):
        UserCF(shrinkage=value)


def make_bundles(rows, validation=(), test=()):
    frames = {
        name: pd.DataFrame(values, columns=["user_id", "item_id", "rating", "timestamp"],
                           dtype="int64")
        for name, values in (("train", rows), ("validation", validation), ("test", test))
    }
    items = sorted({item for values in (rows, validation, test) for _, item, _, _ in values})
    movies = pd.DataFrame({"item_id": items, "title": "Toy", "genres": "Action"})
    train, parts = build_bundles(frames, movies, 4, [1, 3, 5])
    metadata = BundleMetadata(
        "toy", "toy-protocol", "toy-processed", "ml1m-prepared-v1", "d03-v1",
        "sorted-raw-id-v1", "toy-source", "toy-train", "toy-users", "toy-items",
    )
    identity = {"metadata": metadata, "dataset_id": metadata.dataset_id,
                "protocol_id": metadata.protocol_id,
                "processed_fingerprint": metadata.processed_fingerprint}
    return replace(train, **identity), {name: replace(part, **identity) for name, part in parts.items()}


TRAIN = [
    (10, 10, 5, 1), (10, 20, 4, 1), (10, 50, 2, 1),
    (20, 10, 5, 1), (20, 20, 4, 1), (20, 30, 5, 1), (20, 40, 4, 1),
    (30, 10, 5, 1), (30, 30, 5, 1),
    (40, 20, 5, 1), (40, 40, 4, 1), (40, 50, 5, 1),
    (50, 50, 4, 1), (60, 60, 2, 1),
]


@pytest.fixture
def bundles():
    return make_bundles(TRAIN, [(10, 30, 5, 2)], [(10, 40, 5, 3)])


def test_golden_directed_neighborhood(bundles):
    train, _ = bundles
    model = UserCF(2, 1, block_size=2)
    model.fit(train)
    a, b, c, d = sqrt(2) / 3, 1 / 4, 2 / (3 * sqrt(3)), 1 / (2 * sqrt(3))
    expected = [[0, a, b, 0, 0, 0], [a, 0, a, 0, 0, 0], [b, a, 0, 0, 0, 0],
                [0, c, 0, 0, d, 0], [0, 0, 0, d, 0, 0], [0, 0, 0, 0, 0, 0]]
    matrix = model.similarity
    assert isinstance(matrix, csr_matrix) and matrix.has_canonical_format
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix.toarray(), expected, rtol=6e-8, atol=0)
    assert matrix[3, 1] > 0 and matrix[1, 3] == 0
    matrix.data[:] = 0
    assert model.similarity.nnz == 9 and np.all(model.similarity.data > 0)


def test_support_filter_and_cosine_without_shrinkage(bundles):
    train, _ = bundles
    model = UserCF(99, 0, min_support=2, block_size=99)
    model.fit(train)
    assert model.similarity[0, 1] == pytest.approx(1 / sqrt(2))
    assert model.similarity[0, 2] == 0
    assert model.similarity[4].nnz == model.similarity[5].nnz == 0
    assert model.similarity.nnz == 6
    model = UserCF(min_support=100)
    model.fit(train)
    assert model.similarity.nnz == 0


def test_integer_product_does_not_wrap():
    train, _ = make_bundles([(user, item, 5, 1) for user in (10, 20)
                             for item in range(1, 301)])
    model = UserCF(1, 10, block_size=1)
    model.fit(train)
    assert model.similarity[0, 1] == pytest.approx(300 / 310)
    assert model.similarity[1, 0] == pytest.approx(300 / 310)


def test_invalid_training_input_and_failed_refit(bundles):
    train, _ = bundles
    model = UserCF()
    with pytest.raises(ContractError):
        _ = model.similarity
    with pytest.raises(ContractError):
        model.fit(object())
    model.fit(train)
    original = model.similarity.toarray()
    invalid = train.positive.astype(np.float64)
    invalid.data[0] = np.nan
    nonbinary = train.positive.copy()
    nonbinary.data[0] = 2
    duplicate = train.positive.copy()
    duplicate.indices[1] = duplicate.indices[0]
    bad_pointer = train.positive.copy()
    bad_pointer.indptr[-1] -= 1
    bad_activity = {**train.activity, "user_positive_count": np.zeros(6, dtype=np.int64)}
    bad_popularity = {**train.activity, "item_positive_count": train.popularity + 1}
    for bad in (replace(train, metadata=None), replace(train, positive=invalid),
                replace(train, positive=nonbinary), replace(train, activity=bad_activity),
                replace(train, activity=bad_popularity), replace(train, positive=duplicate),
                replace(train, positive=bad_pointer),
                replace(train, activity=None),
                replace(train, mapping=IndexMappings(train.mapping.users, None)),
                replace(train, mapping=IndexMappings(IndexMapping(np.array([], dtype=np.int64)),
                                                     train.mapping.items)),
                replace(train, positive=train.positive[:, :-1])):
        with pytest.raises(ContractError):
            model.fit(bad)
        np.testing.assert_array_equal(model.similarity.toarray(), original)


def test_repeated_fit_replaces_state_deterministically(bundles):
    train, _ = bundles
    model = UserCF(2, 1)
    model.fit(train)
    original = model.similarity
    scores = model.score(10, train.catalog_ids)
    model.fit(train)
    for field in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(original, field), getattr(model.similarity, field))
    assert scores == model.score(10, train.catalog_ids)
    zero, _ = make_bundles([(u, i, 2, t) for u, i, _, t in TRAIN])
    model.fit(zero)
    assert model.similarity.nnz == 0 and model.score(10, train.catalog_ids) == {}


def test_zero_positive_and_unrepresentable_weight(bundles):
    train, _ = make_bundles([(u, i, 2, t) for u, i, _, t in TRAIN])
    model = UserCF()
    model.fit(train)
    assert model.similarity.shape == (6, 6) and model.similarity.nnz == 0
    positive, _ = bundles
    with pytest.raises(ContractError, match="representable"):
        UserCF(shrinkage=1e100).fit(positive)
    tiny = UserCF(shrinkage=1e44)
    tiny.fit(positive)
    assert tiny.similarity.nnz > 0
    assert np.all(tiny.similarity.data > 0)
    assert np.all(tiny.similarity.data < np.finfo(np.float32).tiny)


def test_weighted_scores_and_candidate_alignment(bundles):
    train, _ = bundles
    model = UserCF(2, 1)
    with pytest.raises(ContractError):
        model.score(10, [30])
    model.fit(train)
    a = float(np.float32(sqrt(2) / 3))
    expected = {30: a + 0.25, 40: a}
    assert model.score(10, [60, 40, 30, 30, 999, 50]) == expected
    assert model.score(np.int64(10), [30, 40]) == expected
    assert model.score(10, []) == model.score(60, [30]) == model.score(999, [30]) == {}
    assert model.score(40, [10, 30]) == {10: float(model.similarity[3, 1]),
                                         30: float(model.similarity[3, 1])}
    assert rank_candidates(model.score(40, [30, 10]), [30, 10], (), 2) == [10, 30]
    for value in (True, np.bool_(True), 10.0, "10", np.nan):
        with pytest.raises(TypeError):
            model.score(value, [30])
        with pytest.raises(TypeError):
            model.score(10, [value])
    train.positive.data[:] = 0
    assert model.score(10, [30, 40]) == expected


def test_shared_fallback_and_seen_items(bundles):
    train, parts = bundles
    model = UserCF(3, 1)
    model.fit(train)
    assert model.score(10, [50])[50] > 0  # Explicitly requested, but already rated low.
    assert not model.capabilities.supports_zero_positive_items
    result = recommend_with_fallback(train, parts["validation"], model, 10, 5)
    assert result.model_items == (30, 40) and result.fallback_items == (60,)
    assert result.candidate_count == 3 and result.supported_candidate_count == 2
    result = recommend_with_fallback(train, parts["test"], model, 10, 5)
    assert result.model_items == (40,) and result.fallback_items == (60,)
    with pytest.raises(UnknownEntityError):
        recommend_with_fallback(train, parts["validation"], model, 999, 5)
    with pytest.raises(ContractError):
        recommend_with_fallback(train, parts["validation"], model, 60, 5)


def test_empty_neighborhood_uses_shared_popularity(bundles):
    train, parts = bundles
    model = UserCF(min_support=99)
    model.fit(train)
    assert model.score(10, train.catalog_ids) == {}
    result = recommend_with_fallback(train, parts["validation"], model, 10, 5)
    assert result.model_items == () and result.fallback_items == (30, 40, 60)


def test_heldout_fixture_changes_leave_fit_and_scores_unchanged(bundles):
    train, _ = bundles
    other, _ = make_bundles(TRAIN, [(10, 40, 2, 2)], [(10, 60, 5, 3)])
    first, second = UserCF(), UserCF()
    first.fit(train)
    second.fit(other)
    np.testing.assert_array_equal(first.similarity.toarray(), second.similarity.toarray())
    for user in train.mapping.users.raw_ids:
        assert first.score(user, train.catalog_ids) == second.score(user, other.catalog_ids)


@pytest.mark.parametrize("existing_directory", [False, True])
def test_checkpoint_roundtrip(bundles, tmp_path, existing_directory):
    train, parts = bundles
    model = UserCF(2, 1, min_support=2, block_size=3)
    model.fit(train)
    directory = tmp_path / "checkpoint"
    if existing_directory:
        directory.mkdir()
    model.save(directory)
    restored = UserCF.load(directory, train)
    assert (restored.neighborhood_size, restored.shrinkage,
            restored.min_support, restored.block_size) == (2, 1, 2, 3)
    for name in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(model.similarity, name),
                                      getattr(restored.similarity, name))
    for user in train.mapping.users.raw_ids:
        assert model.score(user, train.catalog_ids) == restored.score(user, train.catalog_ids)
    assert recommend_with_fallback(train, parts["validation"], restored, 10, 5) == (
        recommend_with_fallback(train, parts["validation"], model, 10, 5)
    )
    with pytest.raises(FileExistsError):
        model.save(directory)
    with pytest.raises(ContractError):
        UserCF.load(directory, replace(train, metadata=replace(train.metadata,
                                                              train_split_fingerprint="other")))
    shifted = IndexMappings(IndexMapping(train.mapping.users.raw_ids + 1), train.mapping.items)
    with pytest.raises(ContractError, match="mapping or positive history"):
        UserCF.load(directory, replace(train, mapping=shifted))


def test_checkpoint_rejects_tampering_and_incomplete_artifacts(bundles, tmp_path):
    train, _ = bundles
    model = UserCF()
    with pytest.raises(ContractError):
        model.save(tmp_path)
    model.fit(train)
    model.save(tmp_path)
    matrix = tmp_path / "similarity.npz"
    data = matrix.read_bytes()
    matrix.write_bytes(data + b"invalid")
    with pytest.raises(ContractError):
        UserCF.load(tmp_path, train)
    matrix.write_bytes(data)
    metadata = tmp_path / "model_metadata.json"
    original = metadata.read_bytes()
    for field, value in (("model_version", "2"), ("model_id", "itemcf")):
        raw = json.loads(original)
        raw[field] = value
        metadata.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ContractError):
            UserCF.load(tmp_path, train)
    metadata.write_bytes(original)
    (tmp_path / "parameters.json").unlink()
    with pytest.raises(ContractError):
        UserCF.load(tmp_path, train)


@pytest.mark.parametrize("damage", ["dtype", "pointer", "diagonal", "nan", "duplicate"])
def test_checkpoint_rejects_invalid_csr_even_with_updated_hashes(bundles, tmp_path, damage):
    train, _ = bundles
    model = UserCF(2, 1)
    model.fit(train)
    model.save(tmp_path)
    matrix_path = tmp_path / "similarity.npz"
    with np.load(matrix_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if damage == "dtype":
        arrays["data"] = arrays["data"].astype(np.float64)
    elif damage == "pointer":
        arrays["indptr"][-1] -= 1
    elif damage == "diagonal":
        arrays["indices"][0] = 0
    elif damage == "nan":
        arrays["data"][0] = np.nan
    elif damage == "duplicate":
        arrays["indices"][1] = arrays["indices"][0]
    np.savez_compressed(matrix_path, **arrays)
    params_path = tmp_path / "parameters.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    params.pop("manifest_fingerprint")
    params["matrix_sha256"] = sha256(matrix_path)
    params["manifest_fingerprint"] = canonical_hash(params)
    params_path.write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ContractError, match="CSR"):
        UserCF.load(tmp_path, train)
