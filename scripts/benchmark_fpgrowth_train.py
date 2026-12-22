"""M03-D CPU audit. Run from repository root with the locked eda and pipeline extras."""

import argparse
import cProfile
import hashlib
import json
import os
import platform
import pstats
import shutil
import statistics
import struct
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import psutil
from benchmark_itemcf_train import THREADS
from benchmark_usercf_train import latency, measure, sample_users, synthetic_partition

RESERVE = 2 * 1024**3
TIMEOUT = 900


class Progress:
    """Publish phase boundaries and throttled snapshots outside the checkpoint."""

    def __init__(self, directory=None):
        self.path = None
        self.start = self.since = monotonic()
        self.last = self.start
        self.info = {"seconds": {}}
        self.process = psutil.Process()
        if directory is not None:
            try:
                # Only publish into a new, dedicated directory. Standalone workers
                # without this option never write diagnostics beside the data.
                directory.mkdir()
                self.path = directory / "phase.json"
            except OSError as exc:
                self.info["progress_error"] = str(exc)

    def __call__(self, phase, **counts):
        now = monotonic()
        previous = self.info.get("phase")
        if phase == previous and now - self.last < 2:
            return
        if phase != previous:
            if previous:
                self.info["seconds"][previous] = now - self.since
            self.since = now
        self.last = now
        self.info.update(counts, phase=phase, elapsed_s=now - self.start)
        try:
            self.info["rss"] = self.process.memory_info().rss
            if self.path is not None:
                tmp = self.path.with_suffix(".tmp")
                with tmp.open("x", encoding="utf8") as stream:
                    json.dump(self.info, stream, allow_nan=False)
                tmp.replace(self.path)
        except (OSError, psutil.Error) as exc:
            self.info["progress_error"] = str(exc)
            self.path = None


GRID = ((5, 2), (2, 2), (1, 2), (5, 3), (2, 3), (1, 3))


def budget(available):
    return max(0, min(available * 7 // 10, available - RESERVE))


def stop_reason(seconds, rss, limit, available):
    if seconds >= TIMEOUT:
        return "timeout"
    if rss >= limit:
        return "rss"
    if available < RESERVE:
        return "reserve"
    return None


class ResourceStop(RuntimeError):
    """Parent observation remains available when the worker cannot emit progress."""

    def __init__(self, reason, elapsed, current, peak, limit):
        super().__init__(f"{reason}: peak={peak}, limit={limit}")
        self.observation = {
            "reason": reason,
            "elapsed_s": elapsed,
            "rss": current,
            "peak": peak,
            "limit": limit,
        }


def guarded(command, root):
    """One worker at a time. Files avoid blocking on a full stdout pipe."""
    available = psutil.virtual_memory().available
    limit = budget(available)
    if not limit:
        raise RuntimeError("Not enough available memory for reserve")
    env = {**os.environ, **dict.fromkeys(THREADS, "1"), "PYTHONDONTWRITEBYTECODE": "1"}
    start = monotonic()
    peak = 0
    with (root / "worker.out").open("w+b") as out, (root / "worker.err").open("w+b") as err:
        with subprocess.Popen(command, stdout=out, stderr=err, env=env) as proc:
            try:
                monitor = psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:
                        # Windows venv python.exe may only be a forwarding launcher.
                        processes = [monitor, *monitor.children(recursive=True)]
                        memory = []
                        for process in processes:
                            try:
                                memory.append(process.memory_info())
                            except psutil.NoSuchProcess:
                                continue
                    except psutil.NoSuchProcess:
                        break
                    peak = max(peak, sum(max(m.rss, getattr(m, "peak_wset", 0)) for m in memory))
                    elapsed = monotonic() - start
                    reason = stop_reason(elapsed, peak, limit, psutil.virtual_memory().available)
                    if reason:
                        raise ResourceStop(reason, elapsed, sum(m.rss for m in memory), peak, limit)
                    sleep(0.025)
                if proc.wait():
                    err.seek(0)
                    raise RuntimeError(
                        f"exit {proc.returncode}: " + err.read().decode(errors="replace")[-2000:]
                    )
            finally:
                if proc.poll() is None:
                    try:
                        children = monitor.children(recursive=True)
                    except psutil.NoSuchProcess:
                        children = []
                    for child in reversed(children):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                    proc.kill()
                    proc.wait()
                    psutil.wait_procs(children, timeout=5)
        out.seek(0)
        result = json.load(out)
    return {
        **result,
        "available_bytes": available,
        "rss_limit": limit,
        "worker_peak": peak,
        "worker_wall_s": monotonic() - start,
    }


def check_files(data):
    from movie_rec.data.prepared_io import TRAIN_FILES

    if (
        {p.name for p in data.iterdir()} != {"manifest.json", "train"}
        or {p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file()}
        != TRAIN_FILES | {"manifest.json"}
        or any(p.is_symlink() for p in data.rglob("*"))
    ):
        raise ValueError("Expected only manifest and named train files")


def patterns(bits, minimum, length):
    """Count frequent sets and eligible directions by intersections, without storing triples."""
    sizes = [b.bit_count() for b in bits]
    freq = [i for i, v in enumerate(sizes) if v >= minimum]
    edges = {}
    rules = pairs = triples = 0
    for pos, i in enumerate(freq):
        edges[i] = {}
        for j in freq[pos + 1 :]:
            hits = (bits[i] & bits[j]).bit_count()
            if hits >= minimum:
                edges[i][j] = hits
                pairs += 1
                rules += (10 * hits >= 3 * sizes[i]) + (10 * hits >= 3 * sizes[j])
    if length == 3:
        for i, neighbors in edges.items():
            for j, ij in neighbors.items():
                joint = bits[i] & bits[j]
                for k in neighbors.keys() & edges[j].keys():
                    count = (joint & bits[k]).bit_count()
                    if count >= minimum:
                        triples += 1
                        rules += (
                            (10 * count >= 3 * ij)
                            + (10 * count >= 3 * neighbors[k])
                            + (10 * count >= 3 * edges[j][k])
                        )
    return {"singles": len(freq), "pairs": pairs, "triples": triples, "rules": rules}


def preflight(train):
    bits = [0] * train.mapping.shape[1]
    for u, i in zip(*train.positive.nonzero(), strict=True):
        bits[i] |= 1 << int(u)
    return {
        f"{s}-{length}": patterns(bits, (s * len(train.mapping.users) + 99) // 100, length)
        for s, length in GRID
    }


def signature(model, train):
    from movie_rec.evaluation.recommendation import recommend_with_fallback

    state = model._fitted()
    digest = hashlib.sha256()
    for size in (1, 2):
        pack = struct.Struct("<" + "q" * (size + 3)).pack
        for row in state.rows(size):
            digest.update(pack(*row))
    output = hashlib.sha256()
    partition = synthetic_partition(train, sample_users(train, 4))
    for user in partition.eligible_user_ids:
        scores = model.score(user, partition.candidate_ids(user))
        result = recommend_with_fallback(train, partition, model, user, 20)
        output.update(
            json.dumps(
                [sorted(scores.items()), result.model_items, result.fallback_items], allow_nan=False
            ).encode()
        )
    return {
        "rules": model.rule_count,
        "rule_hash": digest.hexdigest(),
        "score_top20_hash": output.hexdigest(),
        "input": state.train.fingerprint(),
    }


def worker(data, mode, s, length, checkpoint, progress_dir=None):
    import numpy as np
    import pandas as pd
    import scipy

    from movie_rec.data.prepared_io import load_train_bundle
    from movie_rec.models.fpgrowth import FPGrowth

    check_files(data)
    progress = Progress(progress_dir)
    progress("read")
    train, read = measure(lambda: load_train_bundle(data))
    if (train.dataset_id, train.protocol_id) != ("ml1m", "warm_topk_v1"):
        raise ValueError("Expected ML-1M primary train")
    model = FPGrowth(s / 100, 0.30, length)
    result = {
        "mode": mode,
        "params": model.params,
        "version": model.model_version,
        "processed": train.processed_fingerprint,
        "train": train.metadata.train_split_fingerprint,
        "read": read,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    if mode == "preflight":
        progress("oracle")
        result["counts"], result["oracle"] = measure(lambda: preflight(train))
        return result
    if mode == "profile":
        progress("profile")
        profiler = cProfile.Profile()
        profiler.runcall(model.fit, train)
        result["functions"] = [
            {
                "name": name,
                "line": line,
                "calls": stats[1],
                "self_s": stats[2],
                "cumulative_s": stats[3],
            }
            for (file, line, name), stats in pstats.Stats(profiler).stats.items()
            if Path(file).name == "fpgrowth.py"
        ]
    elif mode == "load":
        progress("load")
        model, result["load"] = measure(lambda: FPGrowth.load(checkpoint, train))
    else:
        progress("snapshot")
        model._progress = progress
        try:
            _, result["fit"] = measure(lambda: model.fit(train))
        finally:
            model._progress = None
    progress("signature")
    result["signature"] = signature(model, train)
    if mode == "fit":
        progress("save")
        _, result["save"] = measure(lambda: model.save(checkpoint))
        result["bytes"] = {p.name: p.stat().st_size for p in checkpoint.iterdir()}
    if mode == "latency":
        progress("latency")
        result["latency"], result["requests"] = measure(lambda: latency(model, train))
        result["refits"] = []
        progress("refits")
        for _ in range(2):
            _, timing = measure(lambda: model.fit(train))
            if signature(model, train) != result["signature"]:
                raise RuntimeError("Refit mismatch")
            result["refits"].append(timing)
    progress("complete")
    result["progress"] = progress.info
    return result


def summary(records):
    table = {}
    for phase in ("fit", "save", "load"):
        times = [
            r[phase]["wall_s"]
            for r in records
            if phase in r and r["params"] == records[0]["params"]
        ]
        if times:
            table[phase] = {
                "n": len(times),
                "min": min(times),
                "max": max(times),
                "median": statistics.median(times),
                "mean": statistics.mean(times),
                "stdev": statistics.stdev(times) if len(times) > 1 else None,
            }
    return table


def audit(data, output):
    from movie_rec.data.prepared_io import TRAIN_FILES

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    sources = [
        Path(__file__),
        Path("src/movie_rec/models/fpgrowth.py"),
        Path("configs/models/fpgrowth.json"),
        Path("scripts/benchmark_usercf_train.py"),
        Path("scripts/benchmark_itemcf_train.py"),
        Path("uv.lock"),
    ]
    records = []
    report = {
        "created": datetime.now(UTC).isoformat(),
        "head": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "python": sys.version,
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cores": os.cpu_count(),
        "ram": psutil.virtual_memory().total,
        "psutil": psutil.__version__,
        "threads": 1,
        "seed": 42,
        "timeout_s": TIMEOUT,
        "reserve": RESERVE,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as stream:
        json.dump(report, stream)
    with TemporaryDirectory(dir=output.parent, prefix="m03-") as folder:
        root = Path(folder)
        isolated = root / "data"
        (isolated / "train").mkdir(parents=True)
        for f in sorted(TRAIN_FILES | {"manifest.json"}):
            if (data / f).is_symlink():
                raise ValueError("Unexpected symlink")
            shutil.copyfile(data / f, isolated / f)

        def persist():
            tmp = root / "progress.json"
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
            tmp.replace(output)

        progress_dir = None
        serial = 0

        def run(mode, s, length, checkpoint):
            nonlocal progress_dir, serial
            print(mode, s, length, flush=True)
            serial += 1
            progress_dir = root / f"progress-{serial}"
            report["active"] = [mode, s, length]
            persist()
            return guarded(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(isolated),
                    "--worker",
                    mode,
                    "--support",
                    str(s),
                    "--length",
                    str(length),
                    "--progress-dir",
                    str(progress_dir),
                    "--checkpoint",
                    str(checkpoint),
                ],
                root,
            )

        try:
            report["preflight"] = run("preflight", 5, 2, root)
            report["warmup"] = run("warmup", 5, 2, root)
            for s, length in GRID:
                expected = report["preflight"]["counts"][f"{s}-{length}"]
                baseline = report["warmup"]["signature"] if (s, length) == (5, 2) else None
                repeats = {(5, 2): 5, (5, 3): 3}.get((s, length), 1)
                for i in range(repeats):
                    checkpoint = root / f"c{s}-{length}-{i}"
                    for mode in ("fit", "load"):
                        row = run(mode, s, length, checkpoint)
                        sig = row["signature"]
                        if (
                            sig["rules"] != expected["rules"]
                            or (baseline and sig != baseline)
                            or sig["input"] != report["warmup"]["signature"]["input"]
                        ):
                            raise RuntimeError("Oracle or replay mismatch")
                        baseline = sig
                        records.append(row)
                    shutil.rmtree(checkpoint)
                if (s, length) == (5, 2):
                    row = run("latency", s, length, root)
                    if row["signature"] != baseline:
                        raise RuntimeError("Latency worker mismatch")
                    report["latency"] = row
                    report["pilot_seconds"] = summary(records)
                    report["profile"] = run("profile", s, length, root)
                    if report["profile"]["signature"] != baseline:
                        raise RuntimeError("Profile worker mismatch")
            report["active"] = None
        except Exception as exc:
            report["error"] = str(exc)
            if isinstance(exc, ResourceStop):
                report["parent_observation"] = exc.observation
            if progress_dir is not None:
                phase = progress_dir / "phase.json"
                try:
                    if phase.is_file():
                        report["last_progress"] = json.loads(phase.read_text(encoding="utf8"))
                except (ValueError, OSError) as diagnostic:
                    report["progress_error"] = str(diagnostic)
            try:
                persist()
            except OSError as diagnostic:
                exc.add_note(f"Cannot persist failure report: {diagnostic}")
            raise
        else:
            persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--worker", choices=["preflight", "warmup", "fit", "load", "latency", "profile"]
    )
    parser.add_argument("--support", type=int)
    parser.add_argument("--length", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--progress-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(
            json.dumps(
                worker(
                    args.data,
                    args.worker,
                    args.support,
                    args.length,
                    args.checkpoint,
                    args.progress_dir,
                ),
                allow_nan=False,
            )
        )
    elif args.output:
        audit(args.data, args.output)
    else:
        parser.error("--output required")


if __name__ == "__main__":
    main()
