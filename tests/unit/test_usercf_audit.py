"""M07-C independent tests. All ratings and artifacts here are synthetic."""
import json
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from test_usercf import TRAIN, make_bundles

from movie_rec.contracts import ContractError
from movie_rec.data.acquisition import sha256
from movie_rec.data.preparation import IndexMapping, IndexMappings
from movie_rec.data.prepared_io import canonical_hash
from movie_rec.evaluation.recommendation import recommend_with_fallback, summarize_fallback
from movie_rec.models.usercf import UserCF


def oracle(rows, user, k, lam, support):
    baskets = {u: set() for u, *_ in rows}
    for u, item, rating, _ in rows:
        if rating >= 4:
            baskets[u].add(item)
    weights = {}
    with localcontext() as ctx:
        ctx.prec = 400
        for v, basket in baskets.items():
            c = Decimal(len(basket & baskets[user]))
            if v != user and c >= support:
                norm = Decimal(len(basket) * len(baskets[user])).sqrt()
                weights[v] = c / norm * c / (c + Decimal.from_float(lam))
        order = sorted(weights, key=lambda v: (-weights[v], v))[:k]
    votes = {}
    for v in sorted(order):
        for item in baskets[v]:
            votes[item] = votes.get(item, 0.) + float(np.float32(float(weights[v])))
    return order, votes


@pytest.mark.parametrize("lam", [0., np.nextafter(0., 1.), np.nextafter(.5, 0.), .5,
                                 np.nextafter(.5, 1.), .123456789, 1e44])
def test_all_prefixes(lam):
    # Supports 25 and 144, intersections 1 and 2: exact tie at lambda=1/2.
    rows = [(7, i, 5, 1) for i in [0, *range(2, 26)]]
    rows += [(91, i, 5, 1) for i in range(144)]
    rows += [(314, i, 4, 1) for i in [0, 1]] + [(400, 146, 2, 1)]
    np.random.default_rng(705).shuffle(rows)
    train, _ = make_bundles(rows)
    users = train.mapping.users.raw_ids
    candidates = list(reversed(train.catalog_ids)) + [999, 1]
    for k in (1, 2, 3, 2**80):
        for block in (1, 3, 2**80):
            model = UserCF(k, lam, block_size=block)
            model.fit(train)
            for u, user in enumerate(users):
                order, votes = oracle(rows, user, k, float(lam), 1)
                # Every prefix reveals the selection order despite canonical CSR storage.
                assert list(users[model.similarity.getrow(u).indices]) == sorted(order)
                assert model.score(user, candidates) == votes


def test_end_to_end_and_snapshot():
    train, parts = make_bundles(TRAIN, [(10, 30, 5, 2)], [(10, 40, 5, 3)])
    model = UserCF(2, 1)
    arrays = [train.positive.indices, train.positive.indptr, train.positive.data,
              *train.activity.values(), train.mapping.users.raw_ids, train.mapping.items.raw_ids]
    copies = [a.copy() for a in arrays]
    model.fit(train)
    _, votes = oracle(TRAIN, 10, 2, 1., 1)
    for name, seen in [('validation', {10, 20, 50}), ('test', {10, 20, 30, 50})]:
        candidates = set(train.catalog_ids) - seen
        supported = sorted(candidates & votes.keys(), key=lambda i: (-votes[i], i))
        popular = {i: sum(item == i and rating >= 4 for _, item, rating, _ in TRAIN)
                   for i in candidates}
        rest = sorted(candidates - votes.keys(), key=lambda i: (-popular[i], i))
        for k in (1, 2, 20):
            result = recommend_with_fallback(train, parts[name], model, 10, k)
            assert result.item_ids == tuple((supported + rest)[:k])
            audit = summarize_fallback([result], parts[name])
            assert audit["candidate_score_coverage"] == len(supported) / len(candidates)
            assert audit["fallback_recommendation_count"] == max(0, len(result.item_ids) - len(supported))
    for a, b in zip(arrays, copies, strict=True):
        np.testing.assert_array_equal(a, b)
    train.positive.indices[:] = 0
    assert model.score(10, train.catalog_ids) == votes


@pytest.mark.parametrize('damage', ['unsorted', 'explicit zero'])
def test_invalid_history(damage):
    train, _ = make_bundles(TRAIN)
    matrix = train.positive.copy()
    if damage == 'unsorted':
        matrix.indices[:2] = matrix.indices[:2][::-1]
    else:
        matrix.data[0] = 0
    with pytest.raises(ContractError):
        UserCF().fit(replace(train, positive=matrix))


def test_inconsistent_checkpoint(tmp_path):
    train, _ = make_bundles([(10, 11, 5, 1), (20, 11, 5, 1), (20, 22, 5, 1)])
    model = UserCF(1, 10)
    model.fit(train)
    model.save(tmp_path)
    path = tmp_path / "parameters.json"
    params = json.loads(path.read_text())
    del params["manifest_fingerprint"]
    params["shrinkage"] = 0
    params["manifest_fingerprint"] = canonical_hash(params)
    path.write_text(json.dumps(params))
    with pytest.raises(ContractError):
        UserCF.load(tmp_path, train)


def test_parameter_boundaries():
    with pytest.raises(ValueError):
        UserCF(shrinkage=Fraction(-1, 10**1000))
    limit = sys.get_int_max_str_digits()
    if limit:
        with pytest.raises(ValueError):
            UserCF(block_size=10**limit)


def test_mapping_checked_before_npz(tmp_path, monkeypatch):
    train, _ = make_bundles(TRAIN)
    model = UserCF()
    model.fit(train)
    model.save(tmp_path)
    shifted = IndexMappings(IndexMapping(train.mapping.users.raw_ids + 1), train.mapping.items)
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("archive opened before identity"))
    with pytest.raises(ContractError, match="mapping or positive history"):
        UserCF.load(tmp_path, replace(train, mapping=shifted))


def test_max_float_shrinkage():
    train, _ = make_bundles(TRAIN)
    with pytest.raises(ContractError, match="representable"):
        UserCF(shrinkage=float(np.finfo(float).max)).fit(train)


@pytest.mark.parametrize("damage", ["shape", "index", "order", "k", "infinite", "disjoint"])
def test_checkpoint_constraints(tmp_path, damage):
    train, _ = make_bundles(TRAIN)
    model = UserCF(2, 1)
    model.fit(train)
    model.save(tmp_path)
    archive = tmp_path / "similarity.npz"
    manifest = tmp_path / "parameters.json"
    with np.load(archive) as saved:
        arrays = dict(saved)
    params = json.loads(manifest.read_text())
    if damage == "shape":
        arrays["shape"][1] += 1
    elif damage == "index":
        arrays["indices"][0] = len(train.mapping.users)
    elif damage == "order":
        arrays["indices"][:2] = arrays["indices"][:2][::-1]
    elif damage == "k":
        params["neighborhood_size"] = 1
    elif damage == "infinite":
        arrays["data"][0] = np.inf
    else:
        # User 50 has a positive history, but shares no positive with user 10.
        arrays["indices"][1] = 4
    np.savez_compressed(archive, **arrays)
    del params["manifest_fingerprint"]
    params["matrix_sha256"] = sha256(archive)
    params["manifest_fingerprint"] = canonical_hash(params)
    manifest.write_text(json.dumps(params))
    with pytest.raises(ContractError):
        UserCF.load(tmp_path, train)
