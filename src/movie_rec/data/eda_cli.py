"""Run reproducible local MovieLens 1M EDA and publish aggregate-only reports."""

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd

from movie_rec.data.acquisition import AcquisitionError, sha256
from movie_rec.data.eda import (
    descriptive_summary,
    development_summary,
    genre_metadata,
    load_verified_data,
    sparsity_blocks,
)
from movie_rec.data.eda_plots import render_figures
from movie_rec.data.eda_temporal import feasibility_report


def run_eda(root: Path, output: Path | None = None) -> dict:
    """Return and save aggregate statistics from a verified D01 release."""
    root = root.resolve()
    output = root / "reports" if output is None else output.resolve()
    start = perf_counter()
    ratings, movies, users, manifest = load_verified_data(root)
    load_seconds = perf_counter() - start
    protocol_path = root / "configs/protocols/warm_topk_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["split"] != "global_temporal" or not protocol["exclude_prior_rated"]:
        raise ValueError(
            "D02 feasibility requires the draft global temporal and prior-rated exclusion protocol."
        )
    feasibility, train = feasibility_report(ratings, protocol)
    descriptive = descriptive_summary(ratings, movies, users)
    development = development_summary(train, protocol["positive_rating_threshold"])
    development["metadata"] = genre_metadata(
        train, movies[movies["item_id"].isin(train["item_id"])]
    )
    sample = sparsity_blocks(ratings, users, pd.Index(movies["item_id"]))
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, cwd=root, capture_output=True, text=True
    )
    sources = Path(__file__).parent
    lock_path = root / "uv.lock"
    summary = {
        "version": "d02-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": manifest["dataset_id"],
        "source_url": manifest["source_url"],
        "source_files": manifest["files"],
        "d01_validation_version": manifest["validation_version"],
        "d01_validation": manifest["validation"],
        "disk_bytes_including_archive_and_readme": sum(
            f["bytes"] for f in manifest["files"].values()
        ),
        "protocol_status": "proposed_pending_review",
        "code_base_revision": revision.stdout.strip() or None,
        "provenance": {
            "dataset_config_sha256": sha256(root / "configs/datasets/ml1m.json"),
            "protocol_config_sha256": sha256(protocol_path),
            "protocol_snapshot": protocol,
            "dependency_lock_sha256": sha256(lock_path) if lock_path.is_file() else None,
            "source_sha256": {
                name: sha256(sources / name)
                for name in (
                    "acquisition.py",
                    "validation.py",
                    "eda.py",
                    "eda_cli.py",
                    "eda_temporal.py",
                    "eda_plots.py",
                )
            },
        },
        "descriptive_full": descriptive,
        "development_train": development,
        "temporal_feasibility": feasibility,
        "sparsity_sample": sample,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "dependencies": {
                p: version(p) for p in ("numpy", "pandas", "matplotlib", "nbconvert", "ipykernel")
            },
            "loaded_tables_bytes": int(
                ratings.memory_usage(deep=True).sum()
                + movies.memory_usage(deep=True).sum()
                + users.memory_usage(deep=True)
            ),
            "d01_verification_and_load_seconds": round(load_seconds, 3),
        },
    }
    # Prefer failing over serializing NaN/Infinity. No individual IDs or event records are exported.
    json.dumps(summary, allow_nan=False)
    figure_dir = output / "figures/d02_ml1m"
    figures = render_figures(ratings, movies, users, summary, figure_dir)
    summary["figures"] = [f"figures/d02_ml1m/{name}" for name in figures]
    summary["figure_sha256"] = {name: sha256(output / name) for name in summary["figures"]}
    summary["environment"]["total_seconds"] = round(perf_counter() - start, 3)
    output.mkdir(parents=True, exist_ok=True)
    (output / "d02_ml1m_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run local aggregate EDA for verified MovieLens 1M."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output", type=Path, help="Report directory (default: <project-root>/reports)"
    )
    args = parser.parse_args()
    try:
        summary = run_eda(args.project_root, args.output)
    except (AcquisitionError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"D02: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "overview": summary["descriptive_full"]["overview"],
                "figures": summary["figures"],
                "environment": summary["environment"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
