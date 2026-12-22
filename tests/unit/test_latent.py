from math import log, sqrt

import numpy as np
import pytest
from test_content import make_bundles

from movie_rec.contracts import ContractError
from movie_rec.data.negative_sampling import NegativeSampler
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models._latent import bpr_loss, sample_epoch
from movie_rec.models.bpr import BPRMF
from movie_rec.models.lightgcn import LightGCN, normalized_adjacency

torch = pytest.importorskip("torch")
MODELS = [BPRMF, LightGCN]
PARAMS = {"embedding_dim": 8, "lr": 0.05, "epochs": 30, "batch_size": 4, "seed": 42}


@pytest.fixture
def bundles():
    # Users 1-2 like {10, 20, 30}, users 3-4 like {40, 50}; 60 is only rated low.
    rows = [(1, 10, 5, 1), (1, 20, 5, 1), (2, 10, 5, 1), (2, 20, 5, 1), (2, 30, 5, 1),
            (3, 40, 5, 1), (3, 50, 5, 1), (4, 40, 5, 1), (4, 50, 5, 1), (4, 60, 1, 1),
            (5, 60, 2, 1)]
    genres = dict.fromkeys((10, 20, 30, 40, 50, 60), "Drama")
    return make_bundles(rows, genres, [(1, 30, 5, 2)])


def test_loss_matches_hand_computation():
    u, i, j = (torch.tensor([v]) for v in ([1.0, 0.0], [2.0, 0.0], [1.0, 0.0]))
    expected = log(1 + np.exp(-1.0)) + 0.1 * (1 + 4 + 1) / 2
    assert bpr_loss(u, i, j, u, i, j, 0.1).item() == pytest.approx(expected, rel=1e-6)


def test_epoch_samples_are_train_only(bundles):
    train, _ = bundles
    samples = sample_epoch(train, NegativeSampler(train, 42))
    np.testing.assert_array_equal(samples[:, :2], train.positive_pairs)
    assert not train.observed[samples[:, 0], samples[:, 2]].any()
    np.testing.assert_array_equal(samples, sample_epoch(train, NegativeSampler(train, 42)))


def test_adjacency_matches_hand_computation(bundles):
    train, _ = bundles
    matrix = normalized_adjacency(train).toarray()
    np.testing.assert_allclose(matrix, matrix.T)
    users = train.mapping.shape[0]
    assert matrix[0, users] == pytest.approx(1 / sqrt(2 * 2))
    assert matrix[1, users + 2] == pytest.approx(1 / sqrt(3 * 1))
    assert not matrix[4].any() and not matrix[users + 5].any()


def test_propagation_averages_layers(bundles):
    train, _ = bundles
    model = LightGCN(layers=2)
    model._prepare(train)
    adjacency = normalized_adjacency(train).toarray()
    base = np.random.default_rng(0).normal(size=(len(adjacency), 3)).astype(np.float32)
    expected = (base + adjacency @ base + adjacency @ adjacency @ base) / 3
    np.testing.assert_allclose(model._propagate(torch.tensor(base)).numpy(), expected, atol=1e-6)


def test_zero_layers_equals_bpr(bundles):
    train, _ = bundles
    mf, gcn = BPRMF(**PARAMS), LightGCN(layers=0, **PARAMS)
    mf.fit(train)
    gcn.fit(train)
    assert gcn.score(1, train.catalog_ids) == pytest.approx(mf.score(1, train.catalog_ids))


@pytest.mark.parametrize("model_class", MODELS)
def test_learns_and_omits_untrained(bundles, model_class):
    train, validation = bundles
    model = model_class(**PARAMS)
    model.fit(train)
    assert model.loss_history[-1] < model.loss_history[0]
    scores = model.score(1, validation.candidate_ids(1))
    assert set(scores) == {30, 40, 50}
    assert scores[30] > max(scores[40], scores[50])
    assert model.score(5, [10]) == model.score(999, [10]) == model.score(1, []) == {}
    result = recommend_with_fallback(train, validation, model, 1, 5)
    assert result.fallback_items == (60,)


@pytest.mark.parametrize("model_class", MODELS)
def test_seed_and_checkpoint(bundles, model_class, tmp_path):
    train, _ = bundles
    first, second = model_class(**PARAMS), model_class(**PARAMS)
    with pytest.raises(ContractError, match="fitted"):
        first.score(1, [30])
    first.fit(train)
    second.fit(train)
    expected = first.score(1, train.catalog_ids)
    assert expected == second.score(1, train.catalog_ids)
    first.save(tmp_path / "model")
    assert model_class.load(tmp_path / "model", train).score(1, train.catalog_ids) == expected
