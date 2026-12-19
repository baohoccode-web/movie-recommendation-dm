"""Acquire MovieLens 1M into an immutable, verified local directory."""

import hashlib
import json
import shutil
import stat
import tempfile
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from movie_rec.data.validation import SCHEMAS, validate_dataset

MANIFEST_VERSION = "d01-v1"
ARCHIVE = "ml-1m.zip"
SOURCE_FILES = (*SCHEMAS, "README")
MANIFEST = "manifest.json"
# Published at https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5
PUBLISHED_MD5 = "c4d9eecfca2ab87c1945afe126590906"


class AcquisitionError(Exception):
    """Dataset could not be acquired or verified."""


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_published_checksum(path: Path) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if digest != PUBLISHED_MD5:
        raise AcquisitionError("Archive does not match the publisher's MD5 checksum.")


def download(source: str, target: Path) -> None:
    """Download to a staging file and detect interrupted transfers."""
    try:
        with urlopen(source, timeout=60) as response, target.open("xb") as stream:
            shutil.copyfileobj(response, stream)
            expected = response.headers.get("Content-Length")
        if expected is not None and target.stat().st_size != int(expected):
            raise AcquisitionError("Incomplete download (Content-Length mismatch).")
    except (OSError, HTTPException, ValueError) as exc:
        raise AcquisitionError(f"Download failed: {exc}") from exc


def extract_archive(archive: Path, destination: Path) -> None:
    """Extract only the four exact publisher member names into staging."""
    expected = {f"ml-1m/{name}": name for name in SOURCE_FILES}
    try:
        with ZipFile(archive) as zipped:
            members = {}
            for member in zipped.infolist():
                if member.filename == "ml-1m/" and member.is_dir():
                    continue
                mode = stat.S_IFMT(member.external_attr >> 16)
                if (member.filename not in expected or member.filename in members
                        or member.is_dir() or mode not in (0, stat.S_IFREG)):
                    raise AcquisitionError("Unsafe, unexpected or duplicate ZIP member.")
                members[member.filename] = member
            if set(members) != set(expected):
                raise AcquisitionError("Archive is missing required source files.")
            for member_name, filename in expected.items():
                with (
                    zipped.open(members[member_name]) as source,
                    (destination / filename).open("xb") as target,
                ):
                    shutil.copyfileobj(source, target)
    except (BadZipFile, OSError, RuntimeError, EOFError, NotImplementedError) as exc:
        raise AcquisitionError(f"Cannot extract archive: {exc}") from exc


def file_inventory(raw_dir: Path, validation: dict) -> dict:
    inventory = {}
    for name in (ARCHIVE, *SOURCE_FILES):
        path = raw_dir / name
        if not path.is_file() or path.is_symlink():
            raise AcquisitionError(f"Missing or non-regular source file: {name}")
        inventory[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        if name in SCHEMAS:
            inventory[name]["records"] = validation["tables"][name]["records"]
    return inventory


def _validate_release(raw_dir: Path) -> dict:
    result = validate_dataset(raw_dir)
    counts = result["counts"]
    expected_counts = (
        result["tables"]["ratings.dat"]["records"] == 1_000_209
        and counts["catalog_users"] == counts["rated_users"] == 6040
        and counts["min_ratings_per_user"] >= 20
    )
    result["official_counts_match"] = expected_counts
    result["valid"] = result["valid"] and expected_counts
    return result


def _verify_existing(raw_dir: Path, config: dict) -> dict:
    try:
        if raw_dir.is_symlink() or (raw_dir / MANIFEST).is_symlink():
            raise AcquisitionError("Raw directory or manifest is a symbolic link.")
        manifest = json.loads((raw_dir / MANIFEST).read_text(encoding="utf-8"))
        if (manifest["dataset_id"] != config["id"] or manifest["source_url"] != config["source"]
                or manifest["validation_version"] != MANIFEST_VERSION
                or manifest["publisher_md5"] != PUBLISHED_MD5
                or datetime.fromisoformat(manifest["downloaded_at_utc"]).utcoffset() is None):
            raise AcquisitionError("Existing manifest does not match dataset/config/version.")
        # Check hashes before reading potentially corrupted files.
        if file_inventory(raw_dir, manifest["validation"]) != manifest["files"]:
            raise AcquisitionError("Existing files differ from the recorded SHA-256 or size.")
        verify_published_checksum(raw_dir / ARCHIVE)
        # The manifest may have been regenerated locally. Anchor every source file to
        # the verified publisher archive as well as its recorded local digest.
        try:
            with ZipFile(raw_dir / ARCHIVE) as zipped:
                for name in SOURCE_FILES:
                    with zipped.open(f"ml-1m/{name}") as source:
                        digest = hashlib.file_digest(source, "sha256").hexdigest()
                    if digest != manifest["files"][name]["sha256"]:
                        raise AcquisitionError(f"Existing {name} differs from the publisher archive.")
        except (BadZipFile, KeyError, RuntimeError, EOFError, NotImplementedError) as exc:
            raise AcquisitionError("Cannot verify source members in the existing archive.") from exc
        result = _validate_release(raw_dir)
        if not result["valid"] or result != manifest["validation"]:
            raise AcquisitionError("Existing dataset failed validation or differs from manifest.")
        return manifest
    except PermissionError as exc:
        raise AcquisitionError(f"Cannot read existing raw directory: {exc}") from exc
    except (OSError, ValueError, KeyError, TypeError, AcquisitionError) as exc:
        raise AcquisitionError(
            f"Existing raw directory cannot be verified: {exc}. "
            "Preserve it by moving it to a backup location before retrying."
        ) from exc


def acquire_dataset(config_path: Path, project_root: Path) -> dict:
    """Reuse verified data or publish a fully validated staging directory atomically."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["id"] != "ml1m":
        raise AcquisitionError("D01 supports MovieLens 1M only.")
    raw_dir = project_root / config["raw_dir"]
    if raw_dir.exists() or raw_dir.is_symlink():
        return _verify_existing(raw_dir, config)
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ml1m-", dir=raw_dir.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        archive = staging / ARCHIVE
        download(config["source"], archive)
        downloaded_at = datetime.now(UTC).isoformat()
        verify_published_checksum(archive)
        extract_archive(archive, staging)
        validation = _validate_release(staging)
        if not validation["valid"]:
            raise AcquisitionError(f"Source validation failed: {json.dumps(validation)}")
        manifest = {
            "dataset_id": config["id"], "source_url": config["source"],
            "downloaded_at_utc": downloaded_at, "validation_version": MANIFEST_VERSION,
            "publisher_md5": PUBLISHED_MD5,
            "files": file_inventory(staging, validation), "validation": validation,
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            staging.rename(raw_dir)
        except OSError:
            if raw_dir.exists():
                return _verify_existing(raw_dir, config)
            raise
        return manifest
