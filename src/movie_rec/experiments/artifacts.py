"""Local run evidence. Only a completed run has a manifest."""

import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from movie_rec.data.prepared_io import canonical_hash


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, value: dict):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def environment():
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return {
        "git_revision": revision.stdout.strip(),
        "source_hash": canonical_hash(
            {p.as_posix(): digest(p) for p in Path("src/movie_rec").rglob("*.py")}
        ),
        "lock_hash": digest(Path("uv.lock")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "pandas", "pyarrow")},
    }


def peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.size
        ):
            return counters.peak
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def inventory(directory: Path):
    return {
        p.relative_to(directory).as_posix(): digest(p)
        for p in directory.rglob("*")
        if p.is_file() and p not in (directory / "manifest.json", directory / "frozen.json")
    }


def finish(directory: Path, report: dict, manifest: dict):
    records = []
    for k, row in report["by_k"].items():
        records.extend(
            {"user_id": user, "k": k, **metrics} for user, metrics in row.pop("per_user").items()
        )
    pd.DataFrame(records).to_parquet(directory / "per_user.parquet", index=False)
    write(directory / "metrics.json", report)
    write(directory / "logs" / "timing.json", manifest["timing"])
    write(
        directory / "manifest.json",
        {**manifest, "files": inventory(directory), "peak_process_rss_bytes": peak_rss_bytes()},
    )
