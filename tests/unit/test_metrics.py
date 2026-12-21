from math import log2

import pytest

from movie_rec.evaluation.metrics import ranking_metrics


def test_binary_discount_and_ideal():
    row = ranking_metrics([10, 20, 30, 40, 50], {10, 30, 60}, 5)
    assert row == pytest.approx(
        {"precision": 2 / 5, "recall": 2 / 3, "ndcg": 1.5 / (1.5 + 1 / log2(3))}
    )
    assert ranking_metrics([10, 30], {10, 30, 60}, 2)["ndcg"] == 1


def test_short_and_empty():
    assert ranking_metrics([1], {1}, 5) == {"precision": 0.2, "recall": 1, "ndcg": 1}
    assert ranking_metrics([], {1}, 5) == {"precision": 0, "recall": 0, "ndcg": 0}
    assert ranking_metrics([2, 1], {1}, 1)["recall"] == 0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        ranking_metrics([1], {1}, k)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="duplicate"):
        ranking_metrics([1, 1], {1}, 2)
    with pytest.raises(ValueError, match="empty"):
        ranking_metrics([1], set(), 1)
