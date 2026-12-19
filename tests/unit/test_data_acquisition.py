import hashlib
import io
import json
import stat
from zipfile import ZipFile, ZipInfo

import pytest

from movie_rec.data import acquisition
from movie_rec.data.acquisition import AcquisitionError, acquire_dataset, extract_archive
from movie_rec.data.validation import validate_dataset


@pytest.fixture
def synthetic_files(tmp_path):
    raw = tmp_path / "synthetic"
    raw.mkdir()
    (raw / "users.dat").write_bytes(b"1::F::25::0::00123\n2::M::35::1::00000\n")
    (raw / "movies.dat").write_bytes(b"1::Caf\xe9 (2000)::Drama\n2::Example (2000)::Comedy\n")
    (raw / "ratings.dat").write_bytes(b"1::1::5::978300760\n2::1::3::978300761\n")
    (raw / "README").write_text("Synthetic source, not real dataset.", encoding="ascii")
    return raw


def test_valid_data(synthetic_files):
    result = validate_dataset(synthetic_files)
    assert result["valid"]
    assert result["counts"] == {
        "catalog_users": 2, "catalog_movies": 2, "rated_users": 2, "rated_movies": 1,
        "unrated_catalog_movies": 1, "unique_user_item_pairs": 2,
        "min_ratings_per_user": 1, "users_without_rating": 0,
    }
    assert result["rating_range"] == [3, 5]
    assert result["timestamp_range"] == [978300760, 978300761]
    assert result["tables"]["movies.dat"]["invalid_utf8_rows"] == 1
    assert all(not table["issues"] for table in result["tables"].values())


@pytest.mark.parametrize(("filename", "data", "issue"), [
    ("ratings.dat", b"1::1::5\n", "invalid_schema"),
    ("ratings.dat", b"1::1::\n", "invalid_schema"),
    ("ratings.dat", b"1::1::::978300760\n", "missing_values"),
    ("ratings.dat", b"1::1::4.5::978300760\n", "invalid_type"),
    ("ratings.dat", b"1::1::6::978300760\n", "rating_out_of_range"),
    ("ratings.dat", b"1::1::0::978300760\n", "rating_out_of_range"),
    ("ratings.dat", b"1::1::5::0\n", "invalid_timestamp"),
    ("ratings.dat", b"3::1::5::978300760\n", "unknown_user"),
    ("ratings.dat", b"1::3::5::978300760\n", "unknown_movie"),
    ("ratings.dat", b"1::1::\xe9::978300760\n", "invalid_encoding"),
    ("ratings.dat", b"1::1::5::978300760\n1::1::5::978300760\n", "duplicate_records"),
    ("ratings.dat", b"1::1::5::978300760\n1::1::4::978300761\n", "duplicate_user_item"),
    ("movies.dat", b"1::Movie::Comedy\n1::Other::Action\n", "duplicate_primary_key"),
    ("movies.dat", b"1::Movie::Unknown\n", "invalid_genre"),
    ("users.dat", b"1::X::25::0::00123\n", "invalid_demographics"),
])
def test_invalid_data(synthetic_files, filename, data, issue):
    path = synthetic_files / filename
    path.write_bytes(data)
    result = validate_dataset(synthetic_files)
    assert not result["valid"]
    assert result["tables"][filename]["issues"][issue] == 1
    assert path.read_bytes() == data


def test_missing_file(synthetic_files):
    (synthetic_files / "movies.dat").unlink()
    result = validate_dataset(synthetic_files)
    assert not result["valid"]
    assert result["tables"]["movies.dat"]["issues"]["missing_file"] == 1


def test_release_counts_reject_toy_dataset(synthetic_files):
    result = acquisition._validate_release(synthetic_files)
    assert not result["valid"]
    assert not result["official_counts_match"]


@pytest.fixture
def archive(tmp_path, synthetic_files):
    path = tmp_path / "toy.zip"
    with ZipFile(path, "w") as zipped:
        for source in synthetic_files.iterdir():
            zipped.write(source, f"ml-1m/{source.name}")
    return path


@pytest.mark.parametrize("member", ["../escape", "/absolute", "C:/escape", "ml-1m\\escape"])
def test_unsafe_archive(tmp_path, archive, member):
    with ZipFile(archive, "a") as zipped:
        zipped.writestr(member, "unsafe")
    destination = tmp_path / "output"
    destination.mkdir()
    with pytest.raises(AcquisitionError, match="Unsafe"):
        extract_archive(archive, destination)
    assert not list(destination.iterdir())
    assert not (tmp_path / "escape").exists()


def test_symlink_archive(tmp_path):
    archive = tmp_path / "link.zip"
    member = ZipInfo("ml-1m/ratings.dat")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(member, "../elsewhere")
    with pytest.raises(AcquisitionError, match="Unsafe"):
        extract_archive(archive, tmp_path)


def test_missing_archive_member(tmp_path):
    archive = tmp_path / "missing.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("ml-1m/ratings.dat", "missing others")
    with pytest.raises(AcquisitionError, match="missing required"):
        extract_archive(archive, tmp_path)


def test_invalid_zip(tmp_path):
    archive = tmp_path / "invalid.zip"
    archive.write_bytes(b"not a zip")
    with pytest.raises(AcquisitionError, match="Cannot extract"):
        extract_archive(archive, tmp_path)


def test_incomplete_transfer(tmp_path, monkeypatch):
    response = io.BytesIO(b"partial")
    response.headers = {"Content-Length": "20"}
    monkeypatch.setattr(acquisition, "urlopen", lambda *args, **kwargs: response)
    with pytest.raises(AcquisitionError, match="Incomplete download"):
        acquisition.download("https://example.invalid/source.zip", tmp_path / "partial.zip")


@pytest.fixture
def configured_project(tmp_path, archive, monkeypatch):
    config = tmp_path / "dataset.json"
    config.write_text(json.dumps({
        "id": "ml1m", "source": archive.as_uri(), "raw_dir": "data/raw/ml1m",
    }), encoding="utf-8")
    # Keep the real parsing/manifest checks; only waive official release size for the toy.
    monkeypatch.setattr(acquisition, "_validate_release", validate_dataset)
    monkeypatch.setattr(acquisition, "PUBLISHED_MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    return config, tmp_path


def test_acquire_and_reuse(configured_project, monkeypatch):
    config, root = configured_project
    manifest = acquire_dataset(config, root)
    raw = root / "data/raw/ml1m"
    assert manifest["validation"]["valid"]
    assert manifest["files"]["ratings.dat"]["records"] == 2
    assert manifest["files"]["ml-1m.zip"]["sha256"] == acquisition.sha256(raw / "ml-1m.zip")
    assert json.loads((raw / "manifest.json").read_text()) == manifest

    def unexpected_download(*args):
        pytest.fail("Verified existing dataset must not download again")

    monkeypatch.setattr(acquisition, "download", unexpected_download)
    assert acquire_dataset(config, root) == manifest


@pytest.mark.parametrize("filename", ["ratings.dat", "ml-1m.zip", "manifest.json"])
def test_existing_corruption_preserved(configured_project, filename):
    config, root = configured_project
    acquire_dataset(config, root)
    path = root / "data/raw/ml1m" / filename
    path.write_bytes(b"broken")
    with pytest.raises(AcquisitionError, match="Existing raw directory"):
        acquire_dataset(config, root)
    assert path.read_bytes() == b"broken"


def test_existing_manifest_cannot_certify_modified_source(configured_project):
    config, root = configured_project
    manifest = acquire_dataset(config, root)
    raw = root / "data/raw/ml1m"
    path = raw / "ratings.dat"
    changed = b"1::1::4::978300760\n2::1::3::978300761\n"
    path.write_bytes(changed)
    manifest["validation"] = validate_dataset(raw)
    manifest["files"] = acquisition.file_inventory(raw, manifest["validation"])
    (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AcquisitionError, match="differs from the publisher archive"):
        acquire_dataset(config, root)
    assert path.read_bytes() == changed


def test_incomplete_existing_directory(configured_project):
    config, root = configured_project
    raw = root / "data/raw/ml1m"
    raw.mkdir(parents=True)
    with pytest.raises(AcquisitionError, match="Existing raw directory"):
        acquire_dataset(config, root)
    assert raw.is_dir()


def test_corrupt_archive_does_not_publish(configured_project, archive):
    config, root = configured_project
    archive.write_bytes(b"truncated")
    with pytest.raises(AcquisitionError, match="publisher's MD5"):
        acquire_dataset(config, root)
    assert not (root / "data/raw/ml1m").exists()
    assert not list((root / "data/raw").iterdir())


def test_download_failure_does_not_publish(configured_project, archive):
    config, root = configured_project
    archive.unlink()
    with pytest.raises(AcquisitionError, match="Download failed"):
        acquire_dataset(config, root)
    assert not list((root / "data/raw").iterdir())
