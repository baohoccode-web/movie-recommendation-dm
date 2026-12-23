"""M03-B/C: independent enumeration, D04, snapshots and checkpoint integrity."""

import hashlib
import json
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movie_rec.contracts import BundleMetadata, ContractError, UnknownEntityError
from movie_rec.data.preparation import build_bundles
from movie_rec.models import fpgrowth as fp

TOY = ["ABC", "ABC", "AB", "AC", "BC", "ABD", "ABCD", "AD", "CE", ""]
IDS = dict(zip("ABCDEF", [101, 205, 308, 407, 509, 612], strict=True))


def test_vertical_reference_matches_scores_and_fallback(toy, monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    bench = importlib.import_module("benchmark_fpgrowth_train")
    verify = importlib.import_module("verify_fpgrowth_benchmark")
    bits = [0] * toy.mapping.shape[1]
    for u, i in zip(*toy.positive.nonzero(), strict=True):
        bits[i] |= 1 << int(u)
    users = [
        int(u) for band, rows in bench.sample_users(toy, 4).items() if band != "zero" for u in rows
    ]
    rules, scores = verify.reference(toy, bits, 3, users)
    for length in (2, 3):
        model = fp.FPGrowth(0.3, 0.3, length)
        model.fit(toy)
        sig = bench.signature(model, toy)
        assert rules[length - 2] == (sig["rules"], sig["rule_hash"])
        assert scores[length - 2] == sig["score_top20_hash"]


def test_projection_order_matches_v2_reference():
    def baseline(tree, limit, suffix=()):
        for i in reversed(tree.order):
            group = tuple(sorted((*suffix, i)))
            yield group, tree.counts[i]
            if len(group) < limit:
                yield from baseline(fp._Tree(list(tree.paths(i)), tree.minimum), limit, group)

    rng = np.random.default_rng(42)
    for _ in range(10):
        rows = [
            (tuple(np.flatnonzero(rng.random(10) < 0.5).tolist()), int(rng.integers(1, 5)))
            for _ in range(28)
        ]
        for m in (1, 8, 32, 200):
            root = fp._Tree(rows, m)
            for length in (2, 3):
                assert list(root.mine(length)) == list(baseline(root, length))


def test_observer_preserves_snapshot_and_rules(toy):
    events = []
    model = fp.FPGrowth(0.3, 0.6, 3)
    model._progress = lambda phase, **counts: events.append((phase, counts))
    model.fit(toy)
    assert ("rules", {"pairs": 4, "triples": 1, "accepted": 0}) in events
    assert events[-1] == ("sort_index", {"accepted": 9})
    state = model._fitted()
    ref = fitted(toy)._fitted()
    for size in (1, 2):
        assert list(state.rows(size)) == list(ref.rows(size))
    assert model.score(40, [205]) == {205: 0.75}


@pytest.mark.parametrize("limit", [2, 3])
def test_terminal_support_skips_prefix_materialization(monkeypatch, limit):
    rows = [((0, 1, 2), 3), ((1, 2), 1), ((0,), 2), ((0, 1, 3), 2), ((2, 3), 1)]
    root = fp._Tree(rows, 3)
    original = fp._Tree.paths

    def guarded_paths(self, item):
        assert limit == 3 and self is root, "constructed a terminal conditional tree"
        return original(self, item)

    monkeypatch.setattr(fp._Tree, "paths", guarded_paths)
    groups = list(root.mine(limit))
    expected = {}
    for length in range(1, limit + 1):
        for group in combinations(range(4), length):
            count = sum(w for items, w in rows if set(group) <= set(items))
            if count >= 3:
                expected[group] = count
    assert len(groups) == len(expected)
    assert dict(groups) == expected
    assert list(root.mine(limit)) == groups


def test_terminal_weight_and_support_boundary():
    # Prefixes split across nodes. The sum meets m although neither path does.
    rows = [((0, 1, 3), 2), ((0, 2, 3), 2), ((0, 1), 3), ((0, 2), 3)]
    tree = fp._Tree(rows, 4)
    assert len(tree.header[3]) == 2
    assert dict(tree.mine(2)) == {
        (0,): 10,
        (1,): 5,
        (2,): 5,
        (3,): 4,
        (0, 1): 5,
        (0, 2): 5,
        (0, 3): 4,
    }


def _competing_writer(model, directory, barrier, results):
    barrier.wait(timeout=30)
    try:
        model.save(directory)
    except FileExistsError:
        results.put("refused")
    else:
        results.put(model.params["max_len"])


def test_concurrent_checkpoint_writers(toy, tmp_path):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    results = ctx.Queue()
    models = [fitted(toy, n) for n in (2, 3)]
    children = [
        ctx.Process(target=_competing_writer, args=(model, tmp_path, barrier, results))
        for model in models
    ]
    try:
        for child in children:
            child.start()
        for child in children:
            child.join(timeout=45)
            assert child.exitcode == 0
        outcomes = [results.get(timeout=5) for _ in children]
        assert outcomes.count("refused") == 1
        restored = fp.FPGrowth.load(tmp_path, toy)
        assert restored.params["max_len"] in outcomes
        assert restored.score(40, [205]) == {205: 0.75 if 3 in outcomes else 5 / 7}
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join()
        results.close()


@pytest.mark.parametrize("stage", ["npz", "json", "sidecar"])
def test_failed_save_is_not_published(toy, tmp_path, monkeypatch, stage):
    from movie_rec.contracts import ModelArtifactMetadata

    def fail(*args, **kwargs):
        raise OSError("write interrupted")

    model = fitted(toy)
    with monkeypatch.context() as patch:
        if stage == "npz":
            patch.setattr(np, "savez", fail)
        elif stage == "json":
            patch.setattr(json, "dump", fail)
        else:
            patch.setattr(ModelArtifactMetadata, "save", fail)
        with pytest.raises(OSError, match="interrupted"):
            model.save(tmp_path)
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, toy)
    with pytest.raises(FileExistsError):
        model.save(tmp_path)
    retry = tmp_path / "mô hình mới"
    model.save(retry)
    for _ in range(3):
        assert fp.FPGrowth.load(retry, toy).score(40, [205]) == {205: 0.75}


@pytest.mark.parametrize("file", ["rules.npz", "model_metadata.json", "fpgrowth.json"])
def test_truncated_file(toy, tmp_path, file):
    fitted(toy).save(tmp_path)
    path = tmp_path / file
    path.write_bytes(path.read_bytes()[:12])
    if file == "rules.npz":
        cfg = tmp_path / "fpgrowth.json"
        contents = json.loads(cfg.read_text())
        contents["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        cfg.write_text(json.dumps(contents))
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, toy)


def test_preserve_unrelated_file(toy, tmp_path):
    path = tmp_path / "prior.txt"
    path.write_text("original")
    with pytest.raises(FileExistsError):
        fitted(toy).save(tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == "original"


def swap_history(train):
    # Exchange C and D between AC and ABD. Both rows stay sorted and all margins match.
    x = train.positive
    a, b = x.indptr[3] + 1, x.indptr[5] + 2
    x.indices[a], x.indices[b] = x.indices[b], x.indices[a]


@pytest.mark.parametrize("restore", [False, True])
def test_snapshot_after_fit_or_load(toy, tmp_path, restore):
    model = fitted(toy)
    if restore:
        model.save(tmp_path / "first")
        model = fp.FPGrowth.load(tmp_path / "first", toy)
    swap_history(toy)
    toy.activity["item_positive_count"][:] = 0
    for axis in (toy.mapping.users, toy.mapping.items):
        axis.raw_ids.setflags(write=True)
        axis.raw_ids[:] += 1000
    assert model.score(40, [205]) == {205: 0.75}
    model.save(tmp_path / "second")
    fresh = bundle(TOY)[0]
    assert fp.FPGrowth.load(tmp_path / "second", fresh).score(40, [205]) == {205: 0.75}


@pytest.mark.parametrize("change", ["users", "items", "history", "missing", "forged"])
def test_input_identity_before_archive(toy, tmp_path, monkeypatch, change):
    from movie_rec.data.preparation import IndexMapping

    fitted(toy).save(tmp_path)
    if change == "history":
        swap_history(toy)
    elif change in ("users", "items"):
        axis = IndexMapping(getattr(toy.mapping, change).raw_ids + 1000)
        toy = replace(toy, mapping=replace(toy.mapping, **{change: axis}))
    else:
        path = tmp_path / "fpgrowth.json"
        config = json.loads(path.read_text())
        if change == "missing":
            config.pop("input_fingerprint", None)
        else:
            config["input_fingerprint"] = "0" * 64
        path.write_text(json.dumps(config))
    monkeypatch.setattr(fp, "_digest", lambda *_: pytest.fail("opened NPZ before checking train"))
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, toy)


@pytest.mark.parametrize("change", ["pair", "triple", "denominator"])
def test_verify_actual_support_after_rehash(tmp_path, change):
    rows = TOY if change != "denominator" else ["ABC"] * 3 + ["AB"] + ["A"] * 3 + ["B"] * 3
    train = bundle(rows)[0]
    fitted(train, 2 if change == "pair" else 3).save(tmp_path)
    path = tmp_path / "rules.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if change == "pair":
        arrays["singles"][:2, -2] = 6  # Both directions of AB, really five
    elif change == "triple":
        arrays["pairs"][:, -2] = 4  # Every direction of ABC, really three
    else:
        arrays["pairs"][0, -1] = 5  # AB has no retained singleton rule, really four
    np.savez(path, **arrays)
    config = tmp_path / "fpgrowth.json"
    meta = json.loads(config.read_text())
    meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    config.write_text(json.dumps(meta))
    with pytest.raises(ContractError, match="history"):
        fp.FPGrowth.load(tmp_path, train)


@pytest.mark.parametrize(
    "change",
    [
        "csc",
        "dtype",
        "shape",
        "negative",
        "too_large",
        "nonbinary",
        "duplicate",
        "unsorted",
        "start",
        "end",
        "decreasing",
        "users",
        "items",
        "count_dtype",
        "missing",
    ],
)
def test_invalid_training_input(toy, tmp_path, change):
    model = fitted(toy)
    model.save(tmp_path)
    x = toy.positive.copy()
    assert x.has_canonical_format
    if change == "csc":
        x = x.tocsc()
    if change == "dtype":
        x = x.astype(float)
    if change == "shape":
        x = x[:, :-1]
    if change == "negative":
        x.indices[0] = -1
    if change == "too_large":
        x.indices[-1] = x.shape[1]
    if change == "nonbinary":
        x.data[0] = 0
    if change == "duplicate":
        x.indices[1] = x.indices[0]
    if change == "unsorted":
        x.indices[:2] = [1, 0]
    if change == "start":
        x.indptr[0] = 1
    if change == "end":
        x.indptr[-1] -= 1
    if change == "decreasing":
        x.indptr[2] = 1
    activity = {k: v.copy() for k, v in toy.activity.items()}
    if change == "users":
        activity["user_positive_count"][0] += 1
    if change == "items":
        activity["item_positive_count"][0] += 1
    if change == "count_dtype":
        activity["user_positive_count"] = activity["user_positive_count"].astype(float)
    if change == "missing":
        del activity["user_positive_count"]
    bad = replace(toy, positive=x, activity=activity)
    with pytest.raises(ContractError):
        model.fit(bad)
    assert model.score(40, [205]) == {205: 0.75}
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, bad)


def bundle(rows):
    def frame(events):
        return pd.DataFrame(
            events, columns=["user_id", "item_id", "rating", "timestamp"], dtype="int64"
        )

    events = [
        (10 * u, i, 5 if x in row else 2, 1)
        for u, row in enumerate(rows, 1)
        for x, i in IDS.items()
        if x in row or (u == 1 and all(x not in r for r in rows)) or (not row and x == "F")
    ]
    movies = pd.DataFrame({"item_id": list(IDS.values()), "title": "Toy", "genres": "Action"})
    train, parts = build_bundles(
        {
            "train": frame(events),
            "validation": frame([(90, 101, 5, 2)]),
            "test": frame([(10, 509, 5, 3)]),
        },
        movies,
        4,
        [5, 10, 20],
    )
    meta = BundleMetadata(
        "toy", "protocol", "processed", "schema", "prep", "mapping", "source", "train", "u", "i"
    )
    identity = {
        "metadata": meta,
        "dataset_id": "toy",
        "protocol_id": "protocol",
        "processed_fingerprint": "processed",
    }
    return replace(train, **identity), replace(parts["validation"], **identity)


@pytest.fixture
def toy():
    return bundle(TOY)[0]


def fitted(train, length=3):
    model = fp.FPGrowth(min_support=0.3, min_confidence=0.6, max_len=length)
    model.fit(train)
    return model


def test_reject_v1_sidecar_before_archive(toy, tmp_path, monkeypatch):
    fitted(toy).save(tmp_path)
    path = tmp_path / "model_metadata.json"
    meta = json.loads(path.read_text())
    assert meta["model_version"] == "2"
    meta["model_version"] = "1"
    path.write_text(json.dumps(meta))
    monkeypatch.setattr(fp, "_digest", lambda *_: pytest.fail("read legacy archive"))
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, toy)


def test_index_width_does_not_change_identity(toy, tmp_path):
    model = fitted(toy)
    model.save(tmp_path)
    toy.positive.indices = toy.positive.indices.astype(np.int64)
    toy.positive.indptr = toy.positive.indptr.astype(np.int64)
    assert fp.FPGrowth.load(tmp_path, toy).score(40, [205]) == {205: 0.75}


@pytest.mark.parametrize("length", [2, 3])
def test_permutation_and_replication(toy, length):
    original = fitted(toy, length)
    for rows in (TOY[::-1], TOY * 2):
        transformed = fitted(bundle(rows)[0], length)
        assert transformed.rule_count == original.rule_count
        for i in range(len(TOY)):
            u = len(TOY) - i if len(rows) == len(TOY) else i + 1
            assert transformed.score(10 * u, toy.catalog_ids) == original.score(
                10 * (i + 1), toy.catalog_ids
            )


def test_config_and_overrides():
    params = json.loads(Path("configs/models/fpgrowth.json").read_text())["params"]
    assert params == {"min_support": 0.05, "min_confidence": 0.3, "max_len": 2}
    assert fp.FPGrowth().params == fp.FPGrowth(**params).params == params
    assert fp.FPGrowth(0.02, 0.3, 3).params == {
        "min_support": 0.02,
        "min_confidence": 0.3,
        "max_len": 3,
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("min_support", 0),
        ("min_support", True),
        ("min_support", float("nan")),
        ("min_support", 1.1),
        ("min_confidence", -1),
        ("min_confidence", False),
        ("min_confidence", float("inf")),
        ("min_confidence", "0.5"),
        ("max_len", 1),
        ("max_len", 4),
        ("max_len", True),
        ("max_len", 2.0),
    ],
)
def test_invalid_params(key, value):
    with pytest.raises(ValueError):
        fp.FPGrowth(**{key: value})


def test_weighted_paths_and_local_reordering():
    rows = [(tuple(map("ABC".index, s)), w) for s, w in [("ABC", 3), ("BC", 1), ("A", 2)]]
    tree = fp._Tree(rows, 3)
    assert tree.order == (0, 1, 2)
    sub = fp._Tree(list(tree.paths(2)), 3)
    assert sub.order == (1, 0)
    assert sub.counts == {1: 4, 0: 3}
    assert dict(tree.mine(3))[(0, 1, 2)] == 3


def test_long_path_is_iterative():
    tree = fp._Tree([(tuple(range(1209)), 1)], 1)
    assert list(tree.paths(1208)) == [(tuple(range(1208)), 1)]


def test_hand_counts_and_scores(toy):
    before = toy.positive.copy()
    model = fitted(toy)
    assert model.rule_count == 9
    assert not model.capabilities.supports_zero_positive_items
    assert model.score(30, [308, 407, 509, 612]) == {308: 4 / 6}
    assert model.score(40, [205, 407, 509]) == {205: 3 / 4}
    assert model.score(np.int64(90), [205, np.int32(101), 407, 101]) == {101: 4 / 6, 205: 4 / 6}
    assert model.score(100, [101]) == model.score(10, []) == {}
    pairs = fitted(toy, 2)
    assert pairs.rule_count == 6
    assert pairs.score(40, [205]) == {205: 5 / 7}
    assert (toy.positive != before).nnz == 0


def test_d04_tie_and_fallback():
    from movie_rec.evaluation.recommendation import recommend_with_fallback

    train, validation = bundle(TOY)
    result = recommend_with_fallback(train, validation, fitted(train), 90, 3)
    assert result.model_items == (101, 205)
    assert result.fallback_items == (407,)


def test_pair_only_antecedent():
    train = bundle(["ABC"] * 3 + ["AB"] + ["A"] * 3 + ["B"] * 3)[0]
    assert fitted(train).score(40, [308, 308]) == {308: 0.75}
    assert fitted(train, 2).score(40, [308]) == {}


@pytest.mark.parametrize(
    "rows,s,c",
    [
        (TOY, 0.3, 0.6),
        (["AB"] * 3 + [""] * 7, 0.31, 0.5),
        (["ABC"] * 10, 1, 1),
        ([""] * 10, 0.1, 0.1),
    ],
)
def test_against_exhaustive_subsets(rows, s, c):
    check_exhaustive(rows, s, c, 3)


@pytest.mark.parametrize("seed", range(8))
def test_generated_baskets(seed):
    rng = np.random.default_rng(seed)
    rows = ["".join(i for i in IDS if rng.random() < 0.55) for _ in range(20)]
    check_exhaustive(rows, 0.15, 0.4, 2 + seed % 2)


def check_exhaustive(rows, s, c, length):
    train = bundle(rows)[0]
    model = fp.FPGrowth(s, c, length)
    model.fit(train)

    def count(items):
        return sum(set(items) <= set(row) for row in rows)

    rules = []
    for n in range(2, length + 1):
        for group in combinations(IDS, n):
            hits = count(group)
            if Fraction(hits, len(rows)) < Fraction(str(s)):
                continue
            for dest in group:
                left = set(group) - {dest}
                score = Fraction(hits, count(left))
                if score >= Fraction(str(c)):
                    rules.append((left, dest, float(score)))
    assert model.rule_count == len(rules)
    actual = {
        (row[:-3], row[-3]): row[-2:] for size in (1, 2) for row in model._fitted().rows(size)
    }
    assert actual == {
        (tuple(sorted(list(IDS).index(i) for i in left)), list(IDS).index(dest)): (
            count(left | {dest}),
            count(left),
        )
        for left, dest, _ in rules
    }
    for u, row in enumerate(rows, 1):
        expected = {}
        for left, dest, score in rules:
            if left <= set(row):
                expected[IDS[dest]] = max(score, expected.get(IDS[dest], 0))
        for ids in (list(IDS.values()), list(reversed(IDS.values()))):
            assert model.score(10 * u, ids) == expected


@pytest.mark.parametrize("bad", [True, np.bool_(False), 10.0, "10"])
def test_id_types(toy, bad):
    model = fitted(toy)
    with pytest.raises(TypeError):
        model.score(bad, [])
    with pytest.raises(TypeError):
        model.score(100, [101, bad])


def test_unknown_and_unfitted(toy, tmp_path):
    model = fp.FPGrowth()
    with pytest.raises(ContractError):
        model.score(10, [])
    with pytest.raises(ContractError):
        model.save(tmp_path)
    model.fit(toy)
    with pytest.raises(UnknownEntityError):
        model.score(-1, [])
    with pytest.raises(UnknownEntityError):
        model.score(100, [101, 999])


def test_failed_fit_is_atomic(toy, monkeypatch):
    old = fitted(toy)
    metadata = old.model_metadata
    new = fp.FPGrowth()

    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(fp._Tree, "mine", fail)
    for model in (old, new):
        with pytest.raises(RuntimeError):
            model.fit(replace(toy, metadata=replace(toy.metadata, train_split_fingerprint="new")))
    assert old.model_metadata == metadata
    assert old.score(40, [205]) == {205: 0.75}
    with pytest.raises(ContractError):
        new.score(40, [205])


@pytest.mark.parametrize("rows,length", [(TOY, 2), (TOY, 3), ([""] * 10, 3)])
def test_checkpoint(rows, length, tmp_path):
    train = bundle(rows)[0]
    model = fitted(train, length)
    model.save(tmp_path)
    with pytest.raises(FileExistsError):
        model.save(tmp_path)
    loaded = fp.FPGrowth.load(tmp_path, train)
    assert loaded.params == model.params
    assert loaded.rule_count == model.rule_count
    for u in range(10, 101, 10):
        assert loaded.score(u, train.catalog_ids) == model.score(u, train.catalog_ids)
    other = replace(train, metadata=replace(train.metadata, train_split_fingerprint="other"))
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, other)
    (tmp_path / "rules.npz").unlink()
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, train)


def test_truncated_table_with_updated_digest(toy, tmp_path):
    fitted(toy).save(tmp_path)
    data = tmp_path / "rules.npz"
    path = tmp_path / "fpgrowth.json"
    cfg = json.loads(path.read_text())
    with np.load(data, allow_pickle=False) as archive:
        tables = dict(archive)
    tables["pairs"] = tables["pairs"][:-1]
    np.savez(data, **tables)
    cfg["sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    path.write_text(json.dumps(cfg))
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, toy)


@pytest.mark.parametrize(
    "damage",
    [
        "checksum",
        "counts",
        "duplicate",
        "id",
        "dtype",
        "length",
        "joint",
        "denominator",
        "threshold",
        "shape",
        "partial",
    ],
)
def test_corrupt_state(toy, tmp_path, damage):
    fitted(toy).save(tmp_path)
    data = tmp_path / "rules.npz"
    path = tmp_path / "fpgrowth.json"
    cfg = json.loads(path.read_text())
    with np.load(data, allow_pickle=False) as archive:
        arrays = dict(archive)
    if damage == "checksum":
        data.write_bytes(b"broken")
    elif damage == "partial":
        (tmp_path / "model_metadata.json").unlink()
    else:
        pairs = arrays["pairs"]
        if damage == "counts":
            arrays["counts"][0] -= 1
        if damage == "duplicate":
            pairs[1] = pairs[0]
        if damage == "id":
            pairs[0, 0] = -1
        if damage == "dtype":
            arrays["pairs"] = pairs.astype(float)
        if damage == "length":
            cfg["params"]["max_len"] = 2
        if damage == "joint":
            pairs[0, -2] += 1
        if damage == "denominator":
            pairs[1, -1] += 1
        if damage == "threshold":
            cfg["params"]["min_confidence"] = 0.99
        if damage == "shape":
            arrays["pairs"] = pairs[:, :-1]
        np.savez(data, **arrays)
        cfg["sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
        path.write_text(json.dumps(cfg))
    with pytest.raises(ContractError):
        fp.FPGrowth.load(tmp_path, toy)
