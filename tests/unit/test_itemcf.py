import json
from dataclasses import replace
from math import sqrt

import numpy as np
import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ContractError, Recommender
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMapping, IndexMappings, build_bundles
from movie_rec.data.prepared_io import canonical_hash
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.itemcf import ItemCF


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


def make_bundles(rows, validation_rows, test_rows=()):
    frames = {
        "train": events(rows),
        "validation": events(validation_rows),
        "test": events(test_rows),
    }
    item_ids = sorted({int(item) for frame in frames.values() for item in frame["item_id"]})
    movies = pd.DataFrame({
        "item_id": item_ids,
        "title": "Toy",
        "genres": "Action",
    })
    metadata = BundleMetadata(
        "toy", "toy-protocol", "toy-processed", "ml1m-prepared-v1", "d03-v1",
        "sorted-raw-id-v1", "toy-source", "toy-train", "toy-users", "toy-items",
    )
    identity = {
        "dataset_id": metadata.dataset_id,
        "protocol_id": metadata.protocol_id,
        "processed_fingerprint": metadata.processed_fingerprint,
        "metadata": metadata,
    }
    train, partitions = build_bundles(frames, movies, 4, [5, 10, 20])
    return replace(train, **identity), replace(partitions["validation"], **identity)


# The M02-A golden matrix, plus one user without positive history and an isolated positive item.
TRAIN = [
    (101, 10, 4, 1), (101, 20, 5, 1), (101, 50, 2, 1),
    (202, 10, 5, 1), (202, 30, 4, 1),
    (303, 20, 4, 1), (303, 30, 5, 1),
    (404, 10, 4, 1), (404, 20, 5, 1), (404, 40, 4, 1),
    (505, 50, 1, 1), (606, 60, 5, 1),
]


@pytest.fixture
def bundles():
    return make_bundles(TRAIN, [(202, 50, 5, 2)], [(202, 60, 4, 3)])


def test_golden_source_rows_and_sum(bundles):
    train, validation = bundles
    model: Recommender = ItemCF(neighborhood_size=2, shrinkage=1, block_size=2)
    model.fit(train)
    ab, ac, ad = 4 / 9, 1 / (2 * sqrt(6)), 1 / (2 * sqrt(3))
    expected = np.array([
        [0, ab, 0, ad, 0, 0],
        [ab, 0, 0, ad, 0, 0],
        [ac, ac, 0, 0, 0, 0],
        [ad, ad, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ])
    np.testing.assert_allclose(model.similarity.toarray(), expected, atol=1e-6)
    assert model.score(202, [20, 40, 50, 60]) == pytest.approx({20: ab + ac, 40: ad})
    assert not model.capabilities.supports_zero_positive_items
    assert validation.candidate_ids(202) == (20, 40, 50, 60)
    result = recommend_with_fallback(train, validation, model, 202, 5)
    assert result.model_items == (20, 40)
    assert result.fallback_items == (60, 50)  # Positive count 1 before zero count.
    assert result.supported_candidate_count == 2


@pytest.mark.parametrize("block_size", [1, 2, 256])
@pytest.mark.parametrize("shrinkage, limit", [(0, 10), (1, 1), (10, 2)])
def test_blockwise_matches_dense_oracle(bundles, block_size, shrinkage, limit):
    train, _ = bundles
    model = ItemCF(limit, shrinkage, block_size=block_size)
    model.fit(train)
    x = train.positive.toarray().astype(np.float64)
    gram = x.T @ x
    expected = np.zeros_like(gram)
    for source in range(x.shape[1]):
        edges = []
        for target in range(x.shape[1]):
            co = gram[source, target]
            if source != target and co > 0:
                weight = co / sqrt(gram[source, source] * gram[target, target])
                edges.append((target, weight * co / (co + shrinkage)))
        for target, weight in sorted(
            edges, key=lambda pair: (-pair[1], train.catalog_ids[pair[0]])
        )[:limit]:
            expected[source, target] = weight
    np.testing.assert_allclose(model.similarity.toarray(), expected, atol=1e-6)
    assert np.all(np.diff(model.similarity.indptr) <= limit)
    assert not model.similarity.diagonal().any()
    if limit == 1:
        assert model.similarity[2, 0] > 0 and model.similarity[2, 1] == 0
        assert model.similarity[3, 0] > 0 and model.similarity[3, 1] == 0


def test_co_counts_do_not_overflow_uint8():
    rows = [(user, item, 5, 1) for user in range(1, 301) for item in (10, 20)]
    train, _ = make_bundles(rows, [(1, 30, 4, 2)])
    model = ItemCF(1, 10, block_size=1)
    model.fit(train)
    assert model.similarity[0, 1] == pytest.approx(300 / 310)
    assert model.similarity[1, 0] == pytest.approx(300 / 310)


def test_raw_ids_unsupported_and_train_snapshot(bundles):
    train, _ = bundles
    model = ItemCF(1, 1)
    model.fit(train)
    score = model.score(202, [20, np.int64(20), 30, 40, 50, 60, 999])
    assert score == pytest.approx({20: 4 / 9})
    assert model.score(999, [20]) == {}
    assert model.score(505, [20]) == {}
    assert model.score(606, [10, 20]) == {}
    assert model.score(202, []) == {}
    for invalid in (True, np.bool_(True), 20.0, "20"):
        with pytest.raises(TypeError):
            model.score(202, [invalid])
        with pytest.raises(TypeError):
            model.score(invalid, [20])
    train.positive.data[:] = 0
    assert model.score(202, [20]) == score


def test_shared_wrapper_excludes_low_ratings(bundles):
    train, _ = bundles
    # User 101 has seen 50 with a low rating. Only 60 is relevant but unsupported.
    _, validation = make_bundles(TRAIN, [(101, 60, 5, 2)])
    model = ItemCF(1, 1)
    model.fit(train)
    result = recommend_with_fallback(train, validation, model, 101, 10)
    assert set(result.item_ids) == {30, 40, 60}
    assert 50 not in result.item_ids
    assert result.fallback_items[-1] == 60


def test_heldout_changes_do_not_affect_fit(bundles):
    train, _ = bundles
    other, _ = make_bundles(TRAIN, [(202, 60, 1, 2)], [(202, 50, 5, 3)])
    first, second = ItemCF(2, 1), ItemCF(2, 1)
    first.fit(train)
    second.fit(other)
    np.testing.assert_array_equal(first.similarity.toarray(), second.similarity.toarray())
    assert first.score(202, train.catalog_ids) == second.score(202, other.catalog_ids)


@pytest.mark.parametrize("existing_directory", [False, True])
def test_save_load_equivalence(bundles, tmp_path, monkeypatch, existing_directory):
    train, validation = bundles
    model = ItemCF(2, 1, block_size=2)
    model.fit(train)
    directory = tmp_path / "checkpoint"
    if existing_directory:
        directory.mkdir()
    model.save(directory)
    monkeypatch.setattr(ItemCF, "fit", lambda *_: pytest.fail("load refitted"))
    restored = ItemCF.load(directory, train)
    assert (restored.neighborhood_size, restored.shrinkage, restored.block_size) == (2, 1, 2)
    np.testing.assert_array_equal(restored.similarity.toarray(), model.similarity.toarray())
    for user in train.mapping.users.raw_ids:
        assert restored.score(user, train.catalog_ids) == model.score(user, train.catalog_ids)
    assert recommend_with_fallback(train, validation, restored, 202, 5) == (
        recommend_with_fallback(train, validation, model, 202, 5)
    )
    with pytest.raises(FileExistsError):
        model.save(directory)
    for field in ("train_split_fingerprint", "item_mapping_fingerprint", "user_mapping_fingerprint"):
        different = replace(train, metadata=replace(train.metadata, **{field: "different"}))
        with pytest.raises(ContractError, match="mismatch"):
            ItemCF.load(directory, different)
    shifted_mapping = IndexMappings(train.mapping.users, IndexMapping(
        train.mapping.items.raw_ids + 1
    ))
    with pytest.raises(ContractError, match="mapping or positive history"):
        ItemCF.load(directory, replace(train, mapping=shifted_mapping))
    swapped_history = train.positive[[1, 0, 2, 3, 4, 5]]
    with pytest.raises(ContractError, match="mapping or positive history"):
        ItemCF.load(directory, replace(train, positive=swapped_history))


def test_checkpoint_integrity_and_model_version(bundles, tmp_path):
    train, _ = bundles
    model = ItemCF()
    model.fit(train)
    model.save(tmp_path)
    matrix = tmp_path / "similarity.npz"
    contents = matrix.read_bytes()
    matrix.write_bytes(contents + b"changed")
    with pytest.raises(ContractError, match="checksum"):
        ItemCF.load(tmp_path, train)
    matrix.write_bytes(contents)
    path = tmp_path / "model_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["model_version"] = "1"  # M02-B pilot predates the exact pruning tie rule.
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ContractError, match="mismatch"):
        ItemCF.load(tmp_path, train)


def test_incomplete_checkpoint_is_rejected(bundles, tmp_path):
    train, _ = bundles
    model = ItemCF()
    model.fit(train)
    model.save(tmp_path)
    (tmp_path / "parameters.json").unlink()
    with pytest.raises(ContractError, match="artifact"):
        ItemCF.load(tmp_path, train)


def test_all_zero_positive_matrix(tmp_path):
    train, _ = make_bundles(
        [(user, item, 2, time) for user, item, _, time in TRAIN],
        [(202, 50, 4, 2)],
    )
    model = ItemCF()
    model.fit(train)
    assert model.similarity.nnz == 0
    model.save(tmp_path)
    assert ItemCF.load(tmp_path, train).score(202, [20, 50, 60]) == {}


@pytest.mark.parametrize("corruption", [
    "nan", "inf", "zero_weight", "negative_weight", "above_one", "shape",
    "diagonal", "zero_positive", "pointer", "nonmonotonic_pointer",
    "negative_index", "index_out_of_bounds", "duplicate_index", "unsorted_index",
    "index_dtype", "row_limit",
])
def test_checkpoint_structure_even_with_matching_checksum(bundles, tmp_path, corruption):
    train, _ = bundles
    model = ItemCF(2, 1)
    model.fit(train)
    model.save(tmp_path)
    matrix_path = tmp_path / "similarity.npz"
    with np.load(matrix_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if corruption == "nan":
        arrays["data"][0] = np.nan
    elif corruption == "inf":
        arrays["data"][0] = np.inf
    elif corruption == "zero_weight":
        arrays["data"][0] = 0
    elif corruption == "negative_weight":
        arrays["data"][0] = -0.1
    elif corruption == "above_one":
        arrays["data"][0] = 1.01
    elif corruption == "shape":
        arrays["shape"][0] += 1
    elif corruption == "diagonal":
        arrays["indices"][0] = 0
    elif corruption == "zero_positive":
        arrays["indices"][1] = 4
    elif corruption == "pointer":
        arrays["indptr"][-1] -= 1
    elif corruption == "nonmonotonic_pointer":
        arrays["indptr"][1] = arrays["indptr"][2] + 1
    elif corruption == "negative_index":
        arrays["indices"][0] = -1
    elif corruption == "index_out_of_bounds":
        arrays["indices"][0] = len(train.catalog_ids)
    elif corruption == "duplicate_index":
        arrays["indices"][1] = arrays["indices"][0]
    elif corruption == "unsorted_index":
        arrays["indices"][:2] = arrays["indices"][:2][::-1]
    elif corruption == "index_dtype":
        arrays["indices"] = arrays["indices"].astype(np.int64)
    elif corruption == "row_limit":
        # Add a valid, sorted, off-diagonal edge to row A beyond L=2.
        indices, data = arrays["indices"], arrays["data"]
        arrays["indices"] = np.concatenate((indices[:1], np.array([2], np.int32), indices[1:]))
        arrays["data"] = np.concatenate((data[:1], np.array([0.2], np.float32), data[1:]))
        arrays["indptr"][1:] += 1
    np.savez_compressed(matrix_path, **arrays)
    path = tmp_path / "parameters.json"
    params = json.loads(path.read_text(encoding="utf-8"))
    params.pop("manifest_fingerprint")
    params["matrix_sha256"] = sha256(matrix_path)
    params["manifest_fingerprint"] = canonical_hash(params)
    path.write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ContractError, match="CSR"):
        ItemCF.load(tmp_path, train)


@pytest.mark.parametrize("corruption", [
    "missing_metadata", "missing_matrix", "truncated_archive", "extra_array",
    "parameter_checksum", "wrong_format", "wrong_orientation", "wrong_contract",
    "wrong_model_id", "wrong_input_fingerprint", "unexpected_parameter",
])
def test_checkpoint_file_and_identity_corruption(bundles, tmp_path, corruption):
    train, _ = bundles
    model = ItemCF(2, 1)
    model.fit(train)
    model.save(tmp_path)
    matrix = tmp_path / "similarity.npz"
    metadata = tmp_path / "model_metadata.json"
    path = tmp_path / "parameters.json"
    params = json.loads(path.read_text(encoding="utf-8"))
    fingerprint = params.pop("manifest_fingerprint")
    if corruption == "missing_metadata":
        metadata.unlink()
    elif corruption == "missing_matrix":
        matrix.unlink()
    elif corruption == "truncated_archive":
        matrix.write_bytes(matrix.read_bytes()[:30])
        params["matrix_sha256"] = sha256(matrix)
    elif corruption == "extra_array":
        with np.load(matrix, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        np.savez_compressed(matrix, **arrays, unexpected=np.array([0]))
        params["matrix_sha256"] = sha256(matrix)
    elif corruption == "parameter_checksum":
        params["shrinkage"] = 2
        params["manifest_fingerprint"] = fingerprint
        path.write_text(json.dumps(params), encoding="utf-8")
    elif corruption == "wrong_format":
        params["format_version"] = "2"
    elif corruption == "wrong_orientation":
        params["orientation"] = "target-row"
    elif corruption == "wrong_input_fingerprint":
        params["input_fingerprint"] = "different"
    elif corruption == "unexpected_parameter":
        params["unexpected"] = 1
    else:
        raw = json.loads(metadata.read_text(encoding="utf-8"))
        field = "contract_version" if corruption == "wrong_contract" else "model_id"
        raw[field] = "different"
        metadata.write_text(json.dumps(raw), encoding="utf-8")
        params["metadata_sha256"] = sha256(metadata)
    if corruption != "parameter_checksum":
        params["manifest_fingerprint"] = canonical_hash(params)
        path.write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ContractError):
        ItemCF.load(tmp_path, train)


@pytest.mark.parametrize("params", [
    {"neighborhood_size": 0}, {"neighborhood_size": True}, {"block_size": 1.5},
    {"shrinkage": -1}, {"shrinkage": True}, {"shrinkage": float("inf")},
    {"shrinkage": float("nan")}, {"shrinkage": 10**400},
])
def test_invalid_parameters(params):
    with pytest.raises((ValueError, TypeError)):
        ItemCF(**params)


def test_unrepresentable_positive_weights_fail_fit(bundles):
    # A finite lambda can produce weights below float32's smallest positive value.
    # Reject instead of treating these edges as artificial zeros.
    train, _ = bundles
    model = ItemCF(shrinkage=1e100)
    with pytest.raises(ContractError, match="representable"):
        model.fit(train)
    with pytest.raises(ContractError, match="fitted"):
        model.score(202, [20])


def test_unfitted_and_invalid_train(bundles, tmp_path):
    train, _ = bundles
    model = ItemCF()
    with pytest.raises(ContractError, match="fitted"):
        model.score(202, [20])
    with pytest.raises(ContractError, match="fitted"):
        model.save(tmp_path)
    with pytest.raises(ContractError, match="binary"):
        model.fit(replace(train, positive=train.positive.astype(np.float32)))
    train.activity["item_positive_count"][0] += 1
    with pytest.raises(ContractError, match="counts"):
        model.fit(train)
