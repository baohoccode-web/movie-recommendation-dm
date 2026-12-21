"""M07-D train-only resource audit, following benchmark_itemcf_train's process isolation."""

import argparse
import cProfile
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, process_time

from benchmark_itemcf_train import THREADS, physical_ram
from benchmark_itemcf_train import rss as windows_rss


def rss():
    if sys.platform == "win32":
        return windows_rss()
    if sys.platform == "linux":
        import resource

        current = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return current, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    raise RuntimeError("RSS measurement is supported on Windows and Linux.")


def measure(operation):
    """Sample phase working set, also record the OS's lifetime high-water marks."""
    before, lifetime_before = rss()
    samples = [before]
    finished = Event()

    def sample():
        while not finished.wait(0.002):
            samples.append(rss()[0])

    monitor = Thread(target=sample)
    monitor.start()
    start, cpu_start = perf_counter(), process_time()
    try:
        result = operation()
    finally:
        wall, cpu = perf_counter() - start, process_time() - cpu_start
        end, lifetime_end = rss()
        finished.set()
        monitor.join()
    peak = max(before, end, *samples)
    if lifetime_end > lifetime_before:
        peak = max(peak, lifetime_end)
    return result, {
        "wall_s": wall, "cpu_s": cpu, "baseline_rss": before, "end_rss": end,
        "peak_rss": peak, "incremental_peak_rss": peak - before,
        "lifetime_peak_before": lifetime_before, "lifetime_peak_after": lifetime_end,
        "rss_samples": len(samples),
    }


def csr_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def sample_users(train, count):
    import numpy as np

    degree = np.diff(train.positive.indptr)
    candidates = np.diff(train.observed.indptr) < train.mapping.shape[1]
    rng = np.random.default_rng(42)
    groups = {"low": (degree > 0) & (degree <= 26),
              "medium": (degree >= 27) & (degree <= 110), "high": degree > 110,
              "zero": degree == 0}
    sample = {}
    for group, mask in groups.items():
        rows = np.flatnonzero(mask & candidates)
        if len(rows):
            sample[group] = np.sort(rng.choice(rows, min(count, len(rows)), replace=False))
    return sample


def synthetic_partition(train, sample):
    import numpy as np
    from scipy.sparse import csr_matrix

    from movie_rec.data.preparation import EvaluationPartition, Interactions

    empty = np.empty(0, dtype=np.int64)
    ratings = Interactions(empty, empty, empty.astype(np.float32), empty, empty, empty)
    return EvaluationPartition(
        "validation", train.mapping, ratings, train.observed,
        csr_matrix(train.mapping.shape, dtype=np.uint8),
        np.sort(np.concatenate([rows for group, rows in sample.items() if group != "zero"])),
        {}, train.dataset_id, train.protocol_id, train.processed_fingerprint, train.metadata,
    )


def evidence(model, train):
    from movie_rec.data.prepared_io import array_fingerprint, canonical_hash
    from movie_rec.evaluation.recommendation import recommend_with_fallback

    matrix = model.similarity
    sample = sample_users(train, 8)
    partition = synthetic_partition(train, sample)
    scores, recommendations = [], []
    for group, rows in sample.items():
        for row in rows:
            user = int(train.mapping.users.decode(row))
            candidates = partition.candidate_ids(user)
            for subset in (candidates[:100], candidates[:1000], candidates):
                score = model.score(user, subset)
                assert score == model.score(user, subset[::-1])
                scores.append(score)
            if group == "zero":
                assert not scores[-1]
                continue
            for k in (5, 20, 100):
                result = recommend_with_fallback(train, partition, model, user, k)
                assert len(set(result.item_ids)) == len(result.item_ids) == min(k, len(candidates))
                assert set(result.item_ids) <= set(candidates)
                recommendations.append(asdict(result))
    return {
        "membership_hash": array_fingerprint({"indices": matrix.indices, "indptr": matrix.indptr}),
        "weights_hash": array_fingerprint({"data": matrix.data}),
        "scores_hash": canonical_hash(scores), "recommendations_hash": canonical_hash(recommendations),
        "nnz": matrix.nnz, "neighborhood_bytes": csr_bytes(matrix),
        "history_and_mapping_bytes": csr_bytes(train.positive) + sum(
            axis.raw_ids.nbytes for axis in (train.mapping.users, train.mapping.items)
        ),
    }


def latency(model, train):
    import numpy as np

    from movie_rec.contracts import ContractError
    from movie_rec.evaluation.recommendation import recommend_with_fallback

    sample = sample_users(train, 48)
    partition = synthetic_partition(train, sample)
    rng = np.random.default_rng(42)
    timings = {}
    candidate_counts = {}

    def timed(key, candidates, request):
        start = perf_counter()
        request()
        timings.setdefault(key, []).append((perf_counter() - start) * 1000)
        candidate_counts.setdefault(key, []).append(len(candidates))

    for user in partition.eligible_user_ids[:8]:
        recommend_with_fallback(train, partition, model, user, 20)
    for group, rows in sample.items():
        for row in rows:
            user = int(train.mapping.users.decode(row))
            candidates = partition.candidate_ids(user)
            for size in (100, 1000, "full"):
                subset = candidates if size == "full" else tuple(sorted(
                    rng.choice(candidates, min(size, len(candidates)), replace=False).tolist()
                ))
                for _ in range(30 if group == "zero" else 5):
                    timed(f"score/{group}/{size}", subset,
                          lambda user=user, subset=subset: model.score(user, subset))
            if group == "zero":
                try:
                    recommend_with_fallback(train, partition, model, user, 20)
                except ContractError:
                    pass
                else:
                    raise AssertionError("Zero-positive user was accepted into warm evaluation.")
                continue
            for k in (5, 20, 100):
                for _ in range(5):
                    timed(f"recommend/{group}/{k}", candidates,
                          lambda user=user, k=k: recommend_with_fallback(
                              train, partition, model, user, k))
    for prefix in ("score", "recommend"):
        keys = [key for key in timings if key.startswith(prefix)]
        timings[prefix] = [value for key in keys for value in timings[key]]
        candidate_counts[prefix] = [value for key in keys for value in candidate_counts[key]]
    return {
        key: {"requests": len(values), "median_ms": float(np.median(values)),
              "p95_ms": float(np.percentile(values, 95)), "p99_ms": float(np.percentile(values, 99)),
              "max_ms": max(values), "requests_per_s": 1000 * len(values) / sum(values),
              "candidate_min": min(candidate_counts[key]), "candidate_max": max(candidate_counts[key])}
        for key, values in timings.items()
    }


def scaling(train):
    """Measured sampled user-user products, plus separately profiled exact cutoff work."""
    import numpy as np

    from movie_rec.models.usercf import UserCF

    order = np.random.default_rng(42).permutation(train.mapping.shape[0])
    products = []
    for n in (1350, 2700, len(order)):
        x = train.positive[np.sort(order[:n])].astype(np.int32)
        xt = x.T.tocsr()
        p = np.bincount(x.indices, minlength=x.shape[1]).astype(np.int64)
        start = perf_counter()
        total, maximum = 0, 0
        for lo in range(0, x.shape[0], 256):
            block = (x[lo:lo + 256] @ xt).tocsr()
            total += block.nnz
            maximum = max(maximum, block.nnz)
            del block
        products.append({"users": n, "positives": x.nnz, "sum_item_support_squared": int(p @ p),
                         "top_item_support": int(p.max()), "top10_contribution": float(
                             np.sum(np.sort(p)[-10:] ** 2) / (p @ p)),
                         "gram_nnz": total, "max_block_nnz": maximum,
                         "product_s": perf_counter() - start})
    profile = cProfile.Profile()
    model = UserCF()
    profile.runcall(model.fit, train)
    fraction_functions = [
        {"function": entry.code.co_name, "calls": entry.callcount, "self_s": entry.inlinetime}
        for entry in profile.getstats()
        if hasattr(entry.code, "co_filename") and Path(entry.code.co_filename).name == "fractions.py"
    ]
    return {"products": products, "profiled_fraction_functions": fraction_functions}


def worker(data, checkpoint, mode, block):
    import numpy as np
    import pandas as pd
    import scipy

    from movie_rec.data.prepared_io import TRAIN_FILES, load_train_bundle
    from movie_rec.models.usercf import UserCF

    if {p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file()} != {
        "manifest.json", *TRAIN_FILES,
    }:
        raise ValueError("Use a physically isolated manifest + eight train-file copy.")
    start = perf_counter()
    train = load_train_bundle(data)
    train_load_s = perf_counter() - start
    if (train.dataset_id, train.protocol_id) != ("ml1m", "warm_topk_v1"):
        raise ValueError("Expected primary ML1M train bundle.")
    record = {"mode": mode, "block": block, "process_id": os.getpid(), "train_load_s": train_load_s,
              "train_fingerprint": train.processed_fingerprint,
              "train_split_fingerprint": train.metadata.train_split_fingerprint,
              "shape": train.mapping.shape, "positives": train.positive.nnz,
              "os": platform.platform(), "cpu": platform.processor(), "cores": os.cpu_count(),
              "ram_bytes": physical_ram() if sys.platform == "win32" else (
                  os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")),
              "python": platform.python_version(), "numpy": np.__version__,
              "scipy": scipy.__version__, "pandas": pd.__version__,
              "threads": {key: os.environ.get(key) for key in THREADS}}
    if mode == "load":
        from unittest.mock import patch

        original = UserCF._verify_retained_votes
        edge_seconds = []

        def timed_edges(*args):
            start = perf_counter()
            result = original(*args)
            edge_seconds.append(perf_counter() - start)
            return result

        with patch.object(UserCF, "_verify_retained_votes", timed_edges):
            model, record["load"] = measure(lambda: UserCF.load(checkpoint, train))
        record["edge_validation_s"] = sum(edge_seconds)
    else:
        model = UserCF(block_size=block)
        _, record["fit"] = measure(lambda: model.fit(train))
        if mode == "fit":
            _, record["save"] = measure(lambda: model.save(checkpoint))
            record["checkpoint_bytes"] = {p.name: p.stat().st_size for p in checkpoint.iterdir()}
        elif mode == "latency":
            record["first_fit_evidence"] = evidence(model, train)
            _, record["repeat_same_process_fit"] = measure(lambda: model.fit(train))
            record["latency"] = latency(model, train)
            record["scaling"] = scaling(train)
    record["evidence"] = evidence(model, train)
    record["config"] = {"version": model.model_version, "neighborhood_size": model.neighborhood_size,
                        "shrinkage": model.shrinkage, "min_support": model.min_support,
                        "block_size": model.block_size}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Isolated manifest and train/ only")
    parser.add_argument("--worker", choices=("fit", "load", "latency", "warmup"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--block", type=int, default=256)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.data, args.checkpoint, args.worker, args.block), allow_nan=False))
        return
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}
    with TemporaryDirectory(prefix="m07d-checkpoints-", dir=args.data.resolve().parent) as folder:
        def run(mode, block, checkpoint):
            command = [sys.executable, str(Path(__file__).resolve()), str(args.data.resolve()),
                       "--worker", mode, "--block", str(block), "--checkpoint", str(checkpoint)]
            result = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            print(f"Completed {mode}, block={block}", file=sys.stderr, flush=True)
            return json.loads(result.stdout)

        root = Path(folder)
        warmup = run("warmup", 256, root / "unused")
        records = []
        for repeat in range(5):
            blocks = [256, 64, 128, 512] if repeat < 2 else [256]
            if repeat % 2:
                blocks.reverse()
            for block in blocks:
                directory = root / f"{repeat}-{block}"
                records.append(run("fit", block, directory))
                if block == 256:
                    records.append(run("load", block, directory))
        records.append(run("latency", 256, root / "unused"))
        baseline = warmup["evidence"]
        assert all(record["evidence"] == baseline for record in records)
        assert records[-1]["first_fit_evidence"] == baseline
        source = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__).resolve().relative_to(Path.cwd()), Path("src/movie_rec/models/usercf.py"),
            Path("configs/models/usercf.json"), Path("uv.lock"),
        )}
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        print(json.dumps({"revision": revision, "source_sha256": source,
                          "warmup": warmup, "records": records}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
