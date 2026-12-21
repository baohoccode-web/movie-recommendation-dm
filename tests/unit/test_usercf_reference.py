"""Small, independent exact-order oracle for M07-B (synthetic data only)."""

from fractions import Fraction
from math import inf, nextafter, sqrt

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from test_usercf import make_bundles

from movie_rec.evaluation.ranking import rank_candidates
from movie_rec.models.usercf import UserCF


def from_dense(likes, observed):
    users = np.arange(likes.shape[0]) * 13 + 101
    items = np.arange(likes.shape[1]) * 17 + 2001
    rows = [(int(users[u]), int(items[i]), 5 if likes[u, i] else 2, 1)
            for u, i in zip(*np.nonzero(observed), strict=True)]
    train, _ = make_bundles(rows)
    return train, users, items


def direct_reference(likes, users, limit, shrinkage, min_support):
    """Intersect sets and sort *all* squared similarities as exact rationals."""
    baskets = [set(np.flatnonzero(row)) for row in likes]
    expected = np.zeros((len(users), len(users)), dtype=np.float64)
    lam = Fraction(shrinkage)
    for u, basket in enumerate(baskets):
        available = []
        for v, other in enumerate(baskets):
            common = len(basket & other)
            if u == v or common < min_support:
                continue
            squared_cosine = Fraction(common * common, len(basket) * len(other))
            squared_weight = squared_cosine * (Fraction(common) / (common + lam))**2
            available.append((v, squared_weight))
        available.sort(key=lambda pair: (-pair[1], int(users[pair[0]])))
        for v, squared_weight in available[:limit]:
            expected[u, v] = sqrt(float(squared_weight))
    return expected


def compare_reference(likes, observed, limit, shrinkage, min_support):
    train, users, items = from_dense(likes, observed)
    exact = direct_reference(likes, users, limit, shrinkage, min_support)
    expected = exact.astype(np.float32)
    previous = None
    for block in (1, 3, likes.shape[0] + 5, 3):
        model = UserCF(limit, shrinkage, min_support=min_support, block_size=block)
        model.fit(train)
        matrix = model.similarity
        dense = matrix.toarray()
        assert matrix.has_canonical_format and matrix.dtype == np.float32
        np.testing.assert_array_equal(dense > 0, exact > 0)
        np.testing.assert_allclose(dense, exact, rtol=6e-8, atol=0)
        np.testing.assert_array_equal(dense, expected)
        if previous is not None:
            for field in ("data", "indices", "indptr"):
                np.testing.assert_array_equal(getattr(matrix, field), getattr(previous, field))
        previous = matrix
        # Dense vector multiplication is independent of production vote traversal.
        scores = expected.astype(np.float64) @ likes.astype(np.float64)
        for u, user in enumerate(users):
            for candidates in (list(reversed(items)) + [999999, items[0]], items[~observed[u]]):
                reference = {int(i): float(s) for i, s in zip(items, scores[u], strict=True)
                             if i in candidates and s > 0}
                actual = model.score(user, candidates)
                assert actual.keys() == reference.keys()
                assert actual == pytest.approx(reference, rel=1e-14, abs=0)
                expected_order = sorted(reference, key=lambda item: (-reference[item], item))
                assert rank_candidates(actual, candidates, (), len(items)) == expected_order


@pytest.mark.parametrize("seed", [7, 19, 42, 256, 2026, 31415, 65537, 987654])
@pytest.mark.parametrize("limit,shrinkage,min_support", [(1, 0, 1), (3, 1, 1), (5, 0.5, 2),
                                                         (100, 10, 3)])
def test_randomized_reference(seed, limit, shrinkage, min_support):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(4, 16)), int(rng.integers(5, 21)))
    likes = rng.random(shape) < rng.choice([0.15, 0.35, 0.7, 0.95])
    likes[0, :] = False
    likes[:, 0] = False
    observed = likes | (rng.random(shape) < 0.2)
    observed[0, :] = observed[:, 0] = True  # Anchor the zero-positive axes with low ratings.
    compare_reference(likes, observed, limit, shrinkage, min_support)


def test_cosine_cutoff_mathematical_tie():
    # Query has degree 3, neighbors have degrees 9 and 1; the exact cosines
    # coincide even though the respective float64 divisions round differently.
    likes = np.array([[1] * 9, [1] + [0] * 8, [1] * 3 + [0] * 6], dtype=bool)
    train, _, _ = from_dense(likes, np.ones_like(likes))
    for block in (1, 2, 256):
        model = UserCF(1, 0, block_size=block)
        model.fit(train)
        assert tuple(model.similarity.getrow(2).indices) == (0,)
    compare_reference(likes, np.ones_like(likes), 1, 0, 1)


@pytest.mark.parametrize("shrinkage,winner", [(nextafter(2.0, 0.0), 0), (2.0, 0),
                                              (nextafter(2.0, inf), 1)])
def test_near_equal_shrinkage_cutoff(shrinkage, winner):
    # Supports 1 and 9, overlaps 1 and 2. Lambda=2 is an exact tie;
    # one representable step in either direction makes them genuinely distinct.
    likes = np.array([[1] + [0] * 8, [1] * 9, [1, 1] + [0] * 7], dtype=bool)
    train, _, _ = from_dense(likes, np.ones_like(likes))
    for block in (1, 2, 256):
        model = UserCF(1, shrinkage, block_size=block)
        model.fit(train)
        assert tuple(model.similarity.getrow(2).indices) == (winner,)
    compare_reference(likes, np.ones_like(likes), 1, shrinkage, 1)


@pytest.mark.parametrize("likes", [np.zeros((1, 1), dtype=bool), np.ones((1, 4), dtype=bool),
                                  np.ones((3, 300), dtype=bool), np.eye(4, dtype=bool)])
def test_degenerate_reference(likes):
    compare_reference(likes, np.ones_like(likes), 50, 10, 1)


def test_sparse_products_are_bounded(monkeypatch):
    likes = np.random.default_rng(42).random((17, 23)) < 0.6
    train, _, _ = from_dense(likes, np.ones_like(likes))
    original = csr_matrix.__matmul__
    products = []

    def multiply(left, right):
        result = original(left, right)
        assert issparse(result) and result.dtype == np.int32
        products.append((left.shape, right.shape, result.shape))
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("production fit converted CSR to dense")

    monkeypatch.setattr(csr_matrix, "__matmul__", multiply)
    monkeypatch.setattr(csr_matrix, "toarray", forbidden)
    monkeypatch.setattr(csr_matrix, "todense", forbidden)
    model = UserCF(4, 10, block_size=5)
    model.fit(train)
    assert [out for _, _, out in products] == [(5, 17)] * 3 + [(2, 17)]
    assert all(left[1] == 23 and right == (23, 17) for left, right, _ in products)
    assert model.similarity.nnz <= 17 * 4
