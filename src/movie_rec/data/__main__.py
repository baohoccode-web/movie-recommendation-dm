"""CLI for the D01 dataset acquisition task."""

import argparse
import json
import sys
from pathlib import Path

from movie_rec.data.acquisition import AcquisitionError, acquire_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify MovieLens 1M.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        manifest = acquire_dataset(args.project_root / "configs/datasets/ml1m.json", args.project_root)
    except (AcquisitionError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"D01: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
