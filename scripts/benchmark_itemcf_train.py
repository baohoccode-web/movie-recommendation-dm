"""M02-D CPU resource audit on a prepared train-only ML1M copy (Windows)."""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def rss():
    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("faults", wintypes.DWORD),
            ("peak", ctypes.c_size_t), ("current", ctypes.c_size_t),
            ("rest", ctypes.c_size_t * 6),
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(counters), counters.size
    ):
        raise OSError("GetProcessMemoryInfo failed")
    return counters.current, counters.peak


def physical_ram():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD), ("load", wintypes.DWORD),
            ("total", ctypes.c_uint64), ("rest", ctypes.c_uint64 * 6),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status.total


def measure(data, limit, block):
    import numpy as np
    import scipy

    from movie_rec.data.prepared_io import array_fingerprint, canonical_hash, load_train_bundle
    from movie_rec.evaluation.ranking import rank_candidates
    from movie_rec.models.itemcf import ItemCF

    if (data / "evaluation").exists():
        raise ValueError("Use an isolated manifest + train/ copy.")
    start = perf_counter()
    train = load_train_bundle(data)
    load_seconds = perf_counter() - start
    if train.dataset_id != "ml1m" or train.protocol_id != "warm_topk_v1":
        raise ValueError("Expected ML1M primary train bundle.")
    model = ItemCF(limit, 10, block_size=block)
    baseline, prefit_peak = rss()
    start = perf_counter()
    model.fit(train)
    fit_seconds = perf_counter() - start
    fit_rss, fit_peak = rss()
    matrix = model.similarity
    degree = np.diff(train.positive.indptr).astype(np.int64)
    eligible = np.flatnonzero((degree > 0) & (np.diff(train.observed.indptr) < len(train.catalog_ids)))
    sample = np.sort(np.random.default_rng(42).choice(eligible, size=128, replace=False))
    queries = [
        (int(train.mapping.users.decode(int(u))),
         train.mapping.items.decode(train.negative_pool(int(u))).tolist())
        for u in sample
    ]
    for user, candidates in queries[:8]:
        model.score(user, candidates)
    score_ms, rank_ms, results = [], [], []
    for user, candidates in queries:
        start = perf_counter()
        scores = model.score(user, candidates)
        score_ms.append((perf_counter() - start) * 1000)
        start = perf_counter()
        ranked = rank_candidates(scores, candidates, (), 20)
        rank_ms.append((perf_counter() - start) * 1000)
        results.append((scores, ranked))
    with TemporaryDirectory(prefix="itemcf-m02d-") as folder:
        checkpoint = Path(folder) / "checkpoint"
        start = perf_counter()
        model.save(checkpoint)
        save_seconds = perf_counter() - start
        checkpoint_bytes = sum(p.stat().st_size for p in checkpoint.iterdir())
        start = perf_counter()
        restored = ItemCF.load(checkpoint, train)
        restore_seconds = perf_counter() - start
        restored_matrix = restored.similarity
        for name in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(matrix, name), getattr(restored_matrix, name))
        for (user, candidates), (scores, _) in zip(queries, results, strict=True):
            assert restored.score(user, candidates) == scores
    return {
        "limit": limit, "block": block, "version": model.model_version,
        "fingerprint": train.processed_fingerprint,
        "train_split_fingerprint": train.metadata.train_split_fingerprint,
        "shape": list(train.mapping.shape), "positive_nnz": train.positive.nnz,
        "sum_degree_squared": int(degree @ degree), "max_degree": int(degree.max()),
        "candidate_pairs": sum(len(items) for _, items in queries),
        "supported_pairs": sum(len(scores) for scores, _ in results),
        "load_train_s": load_seconds, "fit_s": fit_seconds, "baseline_rss": baseline,
        "prefit_peak_rss": prefit_peak, "fit_end_rss": fit_rss, "through_fit_peak_rss": fit_peak,
        "full_process_peak_rss": rss()[1],
        "nnz": matrix.nnz, "csr_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
        "matrix_hash": array_fingerprint({
            "data": matrix.data, "indices": matrix.indices, "indptr": matrix.indptr,
        }),
        "score_rank_hash": canonical_hash(results),
        "checkpoint_bytes": checkpoint_bytes, "save_s": save_seconds, "restore_s": restore_seconds,
        "score_ms": score_ms, "rank_ms": rank_ms, "ram_bytes": physical_ram(),
        "os": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "threads": {key: os.environ.get(key) for key in THREADS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--worker", nargs=2, type=int, metavar=("L", "B"))
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(args.data, *args.worker), allow_nan=False))
        return
    env = {**os.environ, **dict.fromkeys(THREADS, "1")}

    def run(limit, block):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(args.data.resolve()),
             "--worker", str(limit), str(block)], env=env, check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout)

    run(50, 256)  # Full unmeasured warm-up; measured fits use fresh processes.
    records = []
    for repeat in range(5):
        configs = [(50, 256), (50, 128), (50, 512), (25, 256), (100, 256), (200, 256)]
        if repeat >= 3:
            configs = configs[:1]
        # Alternate the order of sensitivity runs to limit systematic drift.
        if repeat % 2:
            configs.reverse()
        for limit, block in configs:
            records.append(run(limit, block))
            print(f"completed L={limit} B={block} repeat={repeat + 1}", file=sys.stderr)
    same_l = [r for r in records if r["limit"] == 50]
    assert len({r["matrix_hash"] for r in same_l}) == 1
    assert len({r["score_rank_hash"] for r in same_l}) == 1
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
