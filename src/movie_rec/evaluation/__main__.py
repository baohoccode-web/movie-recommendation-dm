"""Run validation by default. Freeze and test are separate explicit actions."""

import argparse
import json
from pathlib import Path

from movie_rec.experiments.artifacts import read
from movie_rec.experiments.runner import MODELS, freeze, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Prepared data or validation run for --freeze")
    parser.add_argument("--model", default="pop", choices=sorted(MODELS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--test-from", type=Path, metavar="FROZEN_RUN")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.directory)
        return
    path = run(args.directory, args.model, frozen=args.test_from)
    print(json.dumps({"run": str(path), "metrics": read(path / "metrics.json")}, allow_nan=False))


if __name__ == "__main__":
    main()
