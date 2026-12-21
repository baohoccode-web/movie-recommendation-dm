"""Independent dense oracle and integration evidence for M02-C."""

from dataclasses import replace
from fractions import Fraction
from math import inf, nextafter, sqrt

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix, csr_matrix, issparse

from movie_rec.contracts import BundleMetadata, ContractError, UnknownEntityError
from movie_rec.data.preparation import build_bundles, build_train
from movie_rec.evaluation.ranking import rank_candidates
from movie_rec.evaluation.recommendation import recommend_with_fallback, summarize_fallback
from movie_rec.models.itemcf import ItemCF

SEEDS = (7, 19, 42, 123, 256, 512, 2026, 31415, 65537, 8675309, 271828, 987654)
CONFIGS = ((1, 0.0, 1), (3, 1.0, 3), (5, 0.5, 4), (100, 10.0, 100))


def frame(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64")


def bind(bundle):
    metadata = BundleMetadata(
        "oracle", "oracle-protocol", "oracle-processed", "ml1m-prepared-v1",
        "d03-v1", "sorted-raw-id-v1", "oracle-source", "oracle-split",
        "oracle-users", "oracle-items",
    )
    return replace(
        bundle, metadata=metadata, dataset_id=metadata.dataset_id,
        protocol_id=metadata.protocol_id, processed_fingerprint=metadata.processed_fingerprint,
    )


def from_dense(likes, observed, user_ids, item_ids, validation=(), test=()):
    """Create a D03 fixture from the oracle's raw, pre-mapping matrix."""
    rows = [
        (int(user_ids[u]), int(item_ids[i]), 5 if likes[u, i] else 2, 1)
        for u, i in zip(*np.nonzero(observed), strict=True)
    ]
    movies = pd.DataFrame({"item_id": item_ids, "title": "Toy", "genres": "Action"})
    train, parts = build_bundles(
        {"train": frame(rows), "validation": frame(validation), "test": frame(test)},
        movies, 4, [1, 2, 5],
    )
    return bind(train), {name: bind(part) for name, part in parts.items()}


def dense_reference(likes, item_ids, limit, shrinkage):
    """Use full int64 Gram and exact rational squared weights to select neighbors."""
    x = likes.astype(np.int64)
    co = x.T @ x
    support = co.diagonal()
    norms = np.sqrt(np.outer(support, support))
    cosine = np.divide(co, norms, out=np.zeros(co.shape, dtype=np.float64), where=norms > 0)
    factor = np.divide(
        co, co + shrinkage, out=np.zeros(co.shape, dtype=np.float64), where=co > 0,
    )
    weights = cosine * factor
    np.fill_diagonal(weights, 0)
    pruned = np.zeros_like(weights)
    neighbors = []
    # Squaring positive weights preserves ordering. Exact rationals avoid the
    # roundoff that can separate mathematically identical weights at the L boundary.
    lam = Fraction(shrinkage)
    for source in range(len(item_ids)):
        candidates = []
        for target in np.flatnonzero(weights[source]):
            c = int(co[source, target])
            squared = Fraction(c**4, int(support[source]) * int(support[target])) / (c + lam)**2
            candidates.append((int(target), squared))
        ordered = sorted(candidates, key=lambda pair: (-pair[1], int(item_ids[pair[0]])))
        selected = [target for target, _ in ordered[:limit]]
        neighbors.append(tuple(int(item_ids[target]) for target in selected))
        pruned[source, selected] = weights[source, selected]
    return co, pruned, neighbors


def reference_scores(likes, weights, user_ids, item_ids, raw_user, candidates):
    matches = np.flatnonzero(user_ids == raw_user)
    if not matches.size:
        return {}
    # Use dense matrix/vector multiplication. Inference operates on float32
    # stored weights promoted to float64; keep the full-precision result separately.
    scores = likes[matches[0]].astype(np.float64) @ weights.astype(np.float64)
    return {
        int(item): float(score)
        for item, score in zip(item_ids, scores, strict=True)
        if item in candidates and score > 0
    }


def compare_reference(likes, observed, users, items, limit, shrinkage, block):
    train, _ = from_dense(likes, observed, users, items)
    co, exact_weights, neighbors = dense_reference(likes, items, limit, shrinkage)
    assert np.array_equal(co.diagonal(), likes.sum(axis=0))
    model = ItemCF(limit, shrinkage, block_size=block)
    model.fit(train)
    actual = model.similarity
    expected = exact_weights.astype(np.float32)
    assert actual.has_canonical_format
    np.testing.assert_array_equal(actual.toarray() > 0, expected > 0)
    np.testing.assert_allclose(actual.toarray(), exact_weights, rtol=6e-8, atol=0)
    for source, selected in enumerate(neighbors):
        row = actual.getrow(source)
        assert set(items[row.indices]) == set(selected)
        expected_order = sorted(selected, key=lambda item: (
            -float(expected[source, np.searchsorted(items, item)]), item,
        ))
        actual_order = [
            int(items[index])
            for index, _ in sorted(zip(row.indices, row.data, strict=True),
                                   key=lambda pair: (-float(pair[1]), int(items[pair[0]])))
        ]
        assert actual_order == expected_order
    max_weight = float(np.max(np.abs(actual.toarray() - exact_weights), initial=0))
    max_score = 0.0
    max_quantized_score = 0.0
    checked_rankings = 0
    for u, raw_user in enumerate(users):
        # Full mixed input and unseen subset exercise supported/unsupported keys.
        for candidates in (tuple(reversed(items)) + (999999, int(items[0])),
                           tuple(items[~observed[u]])):
            computed = model.score(int(raw_user), candidates)
            quantized = reference_scores(likes, expected, users, items, raw_user, candidates)
            precise = reference_scores(likes, exact_weights, users, items, raw_user, candidates)
            assert computed.keys() == quantized.keys() == precise.keys()
            for item, score in computed.items():
                assert score == pytest.approx(quantized[item], rel=1e-14, abs=1e-15)
                assert score == pytest.approx(precise[item], rel=6e-8, abs=0)
                max_score = max(max_score, abs(score - precise[item]))
                max_quantized_score = max(max_quantized_score, abs(score - quantized[item]))
            expected_rank = sorted(quantized, key=lambda item: (-quantized[item], item))
            assert rank_candidates(computed, candidates, (), len(items)) == expected_rank
            checked_rankings += 1
    assert model.score(999999, items) == {}
    return max_weight, max_score, max_quantized_score, checked_rankings


@pytest.mark.parametrize("seed", SEEDS)
def test_randomized_dense_reference(seed):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(4, 21)), int(rng.integers(5, 24)))
    users = np.sort(rng.choice(np.arange(100, 900), shape[0], replace=False))
    items = np.sort(rng.choice(np.arange(2000, 9000), shape[1], replace=False))
    likes = rng.random(shape) < rng.choice([0.12, 0.35, 0.7, 0.95])
    likes[0, :] = False
    likes[:, 0] = False
    observed = likes | (rng.random(shape) < 0.2)
    # Low ratings anchor every raw axis in train without adding positives.
    observed[0, :] = True
    observed[:, 0] = True
    evidence = [compare_reference(likes, observed, users, items, *config) for config in CONFIGS]
    print(f"seed={seed} shape={shape} max_weight={max(r[0] for r in evidence):.17g} "
          f"max_score={max(r[1] for r in evidence):.17g} "
          f"max_quantized_score={max(r[2] for r in evidence):.17g} "
          f"rankings={sum(r[3] for r in evidence)}")


def test_m02a_golden_reference():
    likes = np.array([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0],
                      [0, 1, 1, 0, 0], [1, 1, 0, 1, 0]], dtype=bool)
    observed = likes.copy()
    observed[0, 4] = True
    users = np.array([101, 202, 303, 404])
    items = np.array([10, 20, 30, 40, 50])
    co, weights, neighbors = dense_reference(likes, items, 2, 1)
    np.testing.assert_array_equal(co, [
        [3, 2, 1, 1, 0], [2, 3, 1, 1, 0], [1, 1, 2, 0, 0],
        [1, 1, 0, 1, 0], [0, 0, 0, 0, 0],
    ])
    assert neighbors == [(20, 40), (10, 40), (10, 20), (10, 20), ()]
    assert reference_scores(likes, weights, users, items, 202, (20, 40, 50)) == pytest.approx({
        20: 4 / 9 + 1 / (2 * sqrt(6)), 40: 1 / (2 * sqrt(3)),
    })
    compare_reference(likes, observed, users, items, 2, 1, 2)


def test_mathematical_tie_at_pruning_boundary():
    # Source 100 has 3 likes; item 10 overlaps all 3/9, item 20 overlaps 1/1.
    # Both cosine weights equal 1/sqrt(3). Direct divisions round differently.
    likes = np.array([[1, 1, 1], [1, 0, 1], [1, 0, 1],
                      [1, 0, 0], [1, 0, 0], [1, 0, 0],
                      [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=bool)
    users = np.arange(9) * 7 + 101
    items = np.array([10, 20, 100])
    train, _ = from_dense(likes, np.ones_like(likes), users, items)
    model = ItemCF(1, 0, block_size=2)
    model.fit(train)
    assert model.similarity[2, 0] == pytest.approx(1 / sqrt(3))
    assert model.similarity[2, 1] == 0


@pytest.mark.parametrize("shrinkage, winner", [(2.0, 0), (nextafter(2.0, inf), 1)])
def test_exact_order_for_nearly_equal_shrunk_weights(shrinkage, winner):
    # Co-counts 1 and 2, target supports 1 and 9. Equal at lambda=2;
    # a representable increase in lambda strictly favors target 20.
    likes = np.array([[1, 1, 1], [0, 1, 1]] + [[0, 1, 0]] * 7, dtype=bool)
    train, _ = from_dense(
        likes, np.ones_like(likes), np.arange(9) + 100, np.array([10, 20, 100])
    )
    model = ItemCF(1, shrinkage, block_size=2)
    model.fit(train)
    assert tuple(model.similarity.getrow(2).indices) == (winner,)


@pytest.mark.parametrize("likes", [
    np.zeros((1, 1), dtype=bool),
    np.ones((1, 1), dtype=bool),
    np.ones((1, 4), dtype=bool),
    np.ones((300, 2), dtype=bool),
])
def test_degenerate_dense_reference(likes):
    users = np.arange(likes.shape[0]) * 3 + 101
    items = np.arange(likes.shape[1]) * 11 + 1000
    compare_reference(likes, np.ones_like(likes), users, items, 100, 10, 100)


def test_sparse_fit_limits_product_blocks(monkeypatch):
    rng = np.random.default_rng(42)
    likes = rng.random((17, 23)) < 0.6
    train, _ = from_dense(likes, np.ones_like(likes), np.arange(17), np.arange(23) * 5)
    original = csr_matrix.__matmul__
    products = []

    def multiply(left, right):
        result = original(left, right)
        assert issparse(result)
        products.append((left.shape, right.shape, result.shape))
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("production fit converted a sparse matrix to dense")

    monkeypatch.setattr(csr_matrix, "__matmul__", multiply)
    for matrix_type in (csr_matrix, csc_matrix):
        monkeypatch.setattr(matrix_type, "toarray", forbidden)
        monkeypatch.setattr(matrix_type, "todense", forbidden)
    model = ItemCF(4, 10, block_size=5)
    model.fit(train)
    assert [out for _, _, out in products] == [(5, 23)] * 4 + [(3, 23)]
    assert all(left[1] == 17 and right == (17, 23) for left, right, _ in products)
    assert model.similarity.nnz <= 23 * 4


def test_d04_two_partitions_and_diagnostics():
    # A=11, B=23, C=37, D=51, E=81. User 101's low D must be excluded.
    likes = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0],
                      [1, 1, 1, 0, 0], [0, 0, 1, 1, 0],
                      [0, 0, 0, 0, 0]], dtype=bool)
    observed = likes.copy()
    observed[0, 3] = True
    observed[4, 4] = True
    users, items = np.array([101, 205, 309, 413, 517]), np.array([11, 23, 37, 51, 81])
    validation = [(101, 81, 5, 2), (101, 37, 2, 2), (205, 51, 5, 2),
                  (517, 11, 5, 2), (999, 11, 5, 2)]
    test = [(101, 23, 5, 3), (205, 81, 5, 3)]
    train, parts = from_dense(likes, observed, users, items, validation, test)
    model = ItemCF(1, 0, block_size=2)
    model.fit(train)
    val = parts["validation"]
    assert val.eligible_user_ids == (101, 205)
    assert val.candidate_ids(101) == (23, 37, 81)
    assert val.candidate_ids(205) == (11, 37, 51, 81)
    assert model.score(101, val.candidate_ids(101)).keys() == {23}
    assert model.score(205, val.candidate_ids(205)).keys() == {11}
    results = [recommend_with_fallback(train, val, model, u, 3) for u in val.eligible_user_ids]
    assert [r.item_ids for r in results] == [(23, 37, 81), (11, 37, 51)]
    diagnostic = summarize_fallback(results, val)
    assert diagnostic["candidate_count"] == 7
    assert diagnostic["supported_candidate_count"] == 2
    assert diagnostic["unsupported_candidate_count"] == 5
    assert diagnostic["candidate_score_coverage"] == 2 / 7
    assert diagnostic["user_fallback_rate"] == 1
    assert diagnostic["fallback_recommendation_count"] == 4
    assert diagnostic["catalog_coverage_before_fallback"] == 2 / 5
    assert diagnostic["catalog_coverage_after_fallback"] == 5 / 5
    # The synthetic validation low rating and positive both become prior seen.
    synthetic_test = parts["test"]
    assert synthetic_test.eligible_user_ids == (101, 205)
    assert synthetic_test.candidate_ids(101) == (23,)
    assert synthetic_test.candidate_ids(205) == (11, 37, 81)
    assert recommend_with_fallback(train, synthetic_test, model, 101, 5).item_ids == (23,)
    with pytest.raises(ContractError, match="eligible"):
        recommend_with_fallback(train, val, model, 517, 5)
    with pytest.raises(UnknownEntityError):
        recommend_with_fallback(train, val, model, 999, 5)


def test_empty_training_partition_is_outside_d03_contract():
    movies = pd.DataFrame({"item_id": [10], "title": "Toy", "genres": "Action"})
    with pytest.raises(ValueError, match="nonempty training partition"):
        build_train(frame([]), movies, 4)
