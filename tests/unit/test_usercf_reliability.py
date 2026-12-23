"""M07-D checkpoint publication and reader consistency on synthetic train data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event

import numpy as np
import pytest
from test_usercf import TRAIN, make_bundles

from movie_rec.contracts import ContractError
from movie_rec.models.usercf import UserCF


@pytest.fixture
def fitted():
    train, _ = make_bundles(TRAIN)
    model = UserCF(neighborhood_size=2)
    model.fit(train)
    return train, model


def assert_same(first, second, train):
    for name in ("indices", "indptr", "data"):
        np.testing.assert_array_equal(getattr(first.similarity, name),
                                      getattr(second.similarity, name))
    for user in train.mapping.users.raw_ids:
        assert first.score(user, train.catalog_ids) == second.score(user, train.catalog_ids)


@pytest.mark.parametrize("missing", ["similarity.npz", "model_metadata.json", "parameters.json"])
def test_missing_checkpoint_member(fitted, tmp_path, missing):
    train, model = fitted
    model.save(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(ContractError):
        UserCF.load(tmp_path, train)


def test_failed_save_and_recovery(fitted, tmp_path, monkeypatch):
    train, model = fitted
    directory = tmp_path / "failed"

    def interrupt(destination, **arrays):
        destination.write(b"partial")
        raise OSError("injected interrupted save")

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            model.save(directory)
    with pytest.raises(ContractError):
        UserCF.load(directory, train)
    with pytest.raises(FileExistsError):
        model.save(directory)
    recovery = tmp_path / "recovery"
    model.save(recovery)
    before = {p.name: p.read_bytes() for p in recovery.iterdir()}
    with pytest.raises(FileExistsError):
        model.save(recovery)
    assert before == {p.name: p.read_bytes() for p in recovery.iterdir()}
    assert_same(model, UserCF.load(recovery, train), train)


def test_repeated_roundtrips_and_concurrent_readers(fitted, tmp_path):
    train, original = fitted
    model = original
    for cycle in range(3):
        directory = tmp_path / f"cycle-{cycle}"
        model.save(directory)
        with ThreadPoolExecutor(max_workers=2) as pool:
            reads = [pool.submit(UserCF.load, directory, train) for _ in range(2)]
            results = [future.result(timeout=10) for future in reads]
        for restored in results:
            assert_same(original, restored, train)
        model = results[0]


def test_concurrent_writers_and_reader_before_manifest(fitted, tmp_path, monkeypatch):
    train, first = fitted
    second = UserCF(neighborhood_size=1)
    second.fit(train)
    directory = tmp_path / "checkpoint"
    # Synchronize at the first exclusive publication, after both passed the initial check.
    barrier = Barrier(2, timeout=10)
    manifest_open = Event()
    resume = Event()
    original_open = type(directory).open

    def synchronized_open(path, mode="r", *args, **kwargs):
        if path.parent == directory and mode in ("xb", "x"):
            if path.name == "similarity.npz":
                barrier.wait()
            if path.name == "parameters.json":
                manifest_open.set()
                assert resume.wait(10)
        return original_open(path, mode, *args, **kwargs)

    def save(model):
        try:
            model.save(directory)
            return model
        except FileExistsError:
            return None

    monkeypatch.setattr(type(directory), "open", synchronized_open)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writers = [pool.submit(save, model) for model in (first, second)]
        try:
            assert manifest_open.wait(10)
            with pytest.raises(ContractError):
                UserCF.load(directory, train)
        finally:
            resume.set()
        winners = [future.result(timeout=10) for future in writers]
    winner, = [model for model in winners if model is not None]
    assert_same(winner, UserCF.load(directory, train), train)


def test_partial_generation_replacement(fitted, tmp_path):
    train, model = fitted
    first, second = tmp_path / "first", tmp_path / "second"
    model.save(first)
    other = UserCF(neighborhood_size=1)
    other.fit(train)
    other.save(second)
    (first / "similarity.npz").write_bytes((second / "similarity.npz").read_bytes())
    with pytest.raises(ContractError):
        UserCF.load(first, train)
    (first / "parameters.json").write_bytes((second / "parameters.json").read_bytes())
    assert_same(other, UserCF.load(first, train), train)


def test_mixed_train_metadata(fitted, tmp_path):
    train, model = fitted
    first, second = tmp_path / "first", tmp_path / "second"
    model.save(first)
    other_train = replace(train, metadata=replace(train.metadata, train_split_fingerprint="other"))
    other = UserCF(neighborhood_size=2)
    other.fit(other_train)
    other.save(second)
    (first / "model_metadata.json").write_bytes((second / "model_metadata.json").read_bytes())
    with pytest.raises(ContractError):
        UserCF.load(first, other_train)
