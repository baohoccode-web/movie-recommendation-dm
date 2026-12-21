"""M07-D checkpoint publication and reader consistency on synthetic train data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event

import numpy as np
import pytest
from test_usercf import TRAIN, make_bundles

from movie_rec.contracts import ContractError, ModelArtifactMetadata
from movie_rec.models import usercf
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


@pytest.mark.parametrize("failed_member", ["similarity.npz", "model_metadata.json", "parameters.json"])
def test_failed_publication_and_recovery(fitted, tmp_path, monkeypatch, failed_member):
    train, model = fitted
    directory = tmp_path / "failed"
    original = usercf.shutil.copyfileobj

    def interrupt(source, destination):
        if destination.name.endswith(failed_member):
            destination.write(source.read(8))
            raise OSError("injected interrupted copy")
        original(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(usercf.shutil, "copyfileobj", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            model.save(directory)
    assert not list(tmp_path.glob(".usercf-*"))
    with pytest.raises(ContractError):
        UserCF.load(directory, train)
    with pytest.raises(FileExistsError):
        model.save(directory)
    recovery = tmp_path / "recovery"
    model.save(recovery)
    assert_same(model, UserCF.load(recovery, train), train)


def test_stage_failure_and_stale_stage(fitted, tmp_path, monkeypatch):
    train, model = fitted
    directory = tmp_path / "checkpoint"
    stale = tmp_path / ".usercf-stale"
    stale.mkdir()
    (stale / "partial").write_bytes(b"truncated")
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError("staging failed")
        patch.setattr(np, "savez_compressed", fail)
        with pytest.raises(OSError, match="staging failed"):
            model.save(directory)
    assert not directory.exists()
    assert list(tmp_path.glob(".usercf-*")) == [stale]
    model.save(directory)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(FileExistsError):
        model.save(directory)
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}
    assert_same(model, UserCF.load(directory, train), train)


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
        if path.parent == directory and mode == "xb":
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


def test_archive_replaced_after_checksum(fitted, tmp_path, monkeypatch):
    train, model = fitted
    first, second = tmp_path / "first", tmp_path / "second"
    model.save(first)
    other = UserCF(neighborhood_size=1)
    other.fit(train)
    other.save(second)
    original_load = np.load

    def replace_before_decompression(source, *args, **kwargs):
        (first / "similarity.npz").write_bytes((second / "similarity.npz").read_bytes())
        return original_load(source, *args, **kwargs)

    monkeypatch.setattr(np, "load", replace_before_decompression)
    # The decoded archive must be the very bytes covered by the manifest checksum.
    assert_same(model, UserCF.load(first, train), train)
    with pytest.raises(ContractError):
        UserCF.load(first, train)


def test_metadata_replaced_after_validation(fitted, tmp_path, monkeypatch):
    train, model = fitted
    first, second = tmp_path / "first", tmp_path / "second"
    model.save(first)
    other = UserCF(neighborhood_size=2)
    other.fit(replace(train, metadata=replace(train.metadata, train_split_fingerprint="other")))
    other.save(second)
    original = ModelArtifactMetadata.load_for_train

    def replace_after_validation(*args, **kwargs):
        metadata = original(*args, **kwargs)
        for member in ("model_metadata.json", "similarity.npz", "parameters.json"):
            (first / member).write_bytes((second / member).read_bytes())
        return metadata

    monkeypatch.setattr(ModelArtifactMetadata, "load_for_train", replace_after_validation)
    with pytest.raises(ContractError):
        UserCF.load(first, train)
