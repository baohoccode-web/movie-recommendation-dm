"""Verify M03-D aggregate evidence against vertical user sets without mining a tree."""

import argparse
import hashlib
import json
import re
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
from benchmark_usercf_train import sample_users

from movie_rec.data.prepared_io import array_fingerprint

# Raw file hashes from the two historical, uncommitted working trees.
# Git HEAD alone does not identify the implementation that was timed.
BASE_MODEL = "7b5a17b47f966c22993b56e41e074e42ed3cb445d44e525da8d6280fde9bdf44"
BASE_SCRIPT = "662762dbe9c9063cceed148228027f421700da5c4469a221c4fa42a741f7870e"
OPT_MODEL = "265e893313a62f65abbb6218d4c5607b39ea456319bd04d8857e882f40b47809"
OPT_SCRIPT = "e84101fe5d80068ebae7e0d8f37444023a688bb856f22029c50c41e58b2d7016"
SHARED_SOURCES = {
    "fpgrowth.json": "5bad6bfc36ed15d06dde956bb2b97ec39cbcf783229a1f71ae2a7db5090a13b2",
    "uv.lock": "0dcd57065f1f7691f7a9264f7ffaac7fd4ca98adb3d2536517c2ac7a4df13524",
    "benchmark_itemcf_train.py": "7783a86956a193bdbeafef857e992275eb5c65a4181ba47511ba18188670642a",
    "benchmark_usercf_train.py": "ee67c4d92d4a3fe5ec7658faeabe4e04d9235201f5f49c67d6c841b3820c709a",
}
GRID = ((5, 2, 5), (2, 2, 1), (1, 2, 1), (5, 3, 3), (2, 3, 1), (1, 3, 1))


def oracle(bits, minimum, observe=None, after_pairs=None, stats=None):
    """Hash ordered rules at confidence 0.30, first L=2 then L=3, without storing triples."""
    sizes = [b.bit_count() for b in bits]
    items = [i for i, n in enumerate(sizes) if n >= minimum]
    neighbors = {i: {} for i in items}
    for pos, i in enumerate(items):
        for j in items[pos + 1 :]:
            n = (bits[i] & bits[j]).bit_count()
            if n >= minimum:
                neighbors[i][j] = neighbors[j][i] = n
    digest = hashlib.sha256()
    count = 0
    pair = struct.Struct("<4q").pack
    triple = struct.Struct("<5q").pack
    triples = 0
    for i in items:
        accept = observe(bits[i]) if observe else None
        for j, hits in sorted(neighbors[i].items()):
            if 10 * hits >= 3 * sizes[i]:
                count += 1
                digest.update(pair(i, j, hits, sizes[i]))
                if accept:
                    accept(j, hits / sizes[i])
    singles = count, digest.hexdigest()
    if after_pairs:
        after_pairs()
    for i in items:
        for j, total in sorted(neighbors[i].items()):
            if i >= j:
                continue
            left = bits[i] & bits[j]
            accept = observe(left) if observe else None
            for k in sorted(neighbors[i].keys() & neighbors[j].keys()):
                hits = (left & bits[k]).bit_count()
                if j < k and hits >= minimum:
                    # Each unordered triple occurs once with i < j < k, before confidence.
                    triples += 1
                if hits >= minimum and 10 * hits >= 3 * total:
                    digest.update(triple(i, j, k, hits, total))
                    count += 1
                    if accept:
                        accept(k, hits / total)
    if stats is not None:
        stats.update(
            singles=len(items), pairs=sum(map(len, neighbors.values())) // 2, triples=triples
        )
    return singles, (count, digest.hexdigest())


def score_digest(train, samples):
    ids = train.catalog_ids
    popularity = train.popularity
    digest = hashlib.sha256()
    for user in sorted(samples):
        seen = set(train.observed.getrow(user).indices)
        scores = {ids[i]: value for i, value in samples[user].items() if i not in seen}
        ranked = sorted(scores, key=lambda j: (-scores[j], j))[:20]
        remaining = [i for i, item in enumerate(ids) if i not in seen and item not in scores]
        fallback = [
            ids[i]
            for i in sorted(remaining, key=lambda i: (-int(popularity[i]), ids[i]))[
                : 20 - len(ranked)
            ]
        ]
        digest.update(
            json.dumps([sorted(scores.items()), ranked, fallback], allow_nan=False).encode()
        )
    return digest.hexdigest()


def reference(train, bits, minimum, users, stats=None):
    samples = {u: {} for u in users}
    scores_at_length = []

    def observe(left):
        matching = [samples[u] for u in users if (left >> u) & 1]
        if not matching:
            return None

        def accept(item, value):
            for scores in matching:
                if value > scores.get(item, 0):
                    scores[item] = value

        return accept

    def capture():
        scores_at_length.append(score_digest(train, samples))

    checks = oracle(bits, minimum, observe, capture, stats)
    capture()
    return checks, scores_at_length


def input_digest(train):
    x = train.positive
    return array_fingerprint(
        {
            "users": train.mapping.users.raw_ids,
            "items": train.mapping.items.raw_ids,
            "shape": np.asarray(x.shape, dtype=np.int64),
            "indices": x.indices.astype(np.int64, copy=False),
            "indptr": x.indptr.astype(np.int64, copy=False),
            "data": x.data,
        }
    )


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _provenance(report, baseline):
    if report["active"] is not None or "error" in report:
        raise ValueError("Optimized report did not finish")
    if baseline["active"] != ["fit", 1, 3] or not re.fullmatch(
        r"timeout: peak=\d+, limit=\d+", baseline["error"]
    ):
        raise ValueError("Expected the run2 timeout during support=0.01, L=3 fit")
    if datetime.fromisoformat(report["created"]) <= datetime.fromisoformat(baseline["created"]):
        raise ValueError("Expected a later, distinct optimized run")
    if baseline["head"] != "4dac48e0370626d8bd3820fc0a01b0d4243fdbba":
        raise ValueError("Unexpected baseline revision")
    base, optimized = baseline["sha256"], report["sha256"]
    if base["fpgrowth.py"] != BASE_MODEL or base["benchmark_fpgrowth_train.py"] != BASE_SCRIPT:
        raise ValueError("Unexpected baseline sources")
    script = optimized["benchmark_fpgrowth_train.py"]
    if script == OPT_SCRIPT:
        if (
            report["head"] != "571f5d07d8b5e86455646624d887e4d1a356eb5f"
            or optimized["fpgrowth.py"] != OPT_MODEL
        ):
            raise ValueError("Unexpected run3 sources")
    elif (
        script != _hash("scripts/benchmark_fpgrowth_train.py")
        or optimized["fpgrowth.py"] != _hash("src/movie_rec/models/fpgrowth.py")
        or not re.fullmatch("[a-f0-9]{40}", report["head"])
    ):
        raise ValueError("Replay sources differ from checkout")
    for name, digest in SHARED_SOURCES.items():
        if base[name] != digest or optimized[name] != digest:
            raise ValueError(f"Changed common benchmark input: {name}")
    for key in ("cpu", "cores", "os", "ram", "python", "psutil"):
        if not baseline[key] or baseline[key] != report[key]:
            raise ValueError(f"Benchmark environment mismatch: {key}")
    for run in (baseline, report):
        if (run["seed"], run["threads"], run["timeout_s"], run["reserve"]) != (
            42,
            1,
            900,
            2 * 1024**3,
        ):
            raise ValueError("Unexpected seed, threads or resource policy")


def _layout(train, run, old, fingerprint, versions):
    plan = [(s, l, mode) for s, l, n in GRID for mode in ["fit", "load"] * n]
    if old:
        plan = plan[:-2]
    if len(run["records"]) != len(plan):
        raise ValueError(f"Expected {len(plan)} records")
    if set(run["preflight"]["counts"]) != {f"{s}-{l}" for s, l, _ in GRID}:
        raise ValueError("Incorrect preflight grid")
    jobs = list(zip(plan, run["records"], strict=True))
    jobs.extend(((5, 2, mode), run[mode]) for mode in ("preflight", "warmup", "profile", "latency"))
    for (s, l, mode), row in jobs:
        params = {"min_support": s / 100, "min_confidence": 0.3, "max_len": l}
        if row["mode"] != mode or row["params"] != params:
            raise ValueError(f"Unexpected record, expected {mode} {params}")
        if (
            row["processed"] != train.processed_fingerprint
            or row["version"] != "2"
            or row["train"] != train.metadata.train_split_fingerprint
        ):
            raise ValueError(f"Wrong train identity or version in {mode}")
        for key in ("numpy", "scipy") if old else ("numpy", "scipy", "pandas"):
            if not row[key] or row[key] != versions[key]:
                raise ValueError(f"Mismatch in {key} version")
        available = row["available_bytes"]
        limit = min(available * 7 // 10, available - run["reserve"])
        if (
            row["rss_limit"] != limit
            or not 0 < row["worker_peak"] < limit
            or not 0 < row["worker_wall_s"] < run["timeout_s"]
        ):
            raise ValueError("Invalid worker resource evidence")
        if mode == "preflight":
            continue
        if mode in ("fit", "load"):
            for phase in ("fit", "save") if mode == "fit" else ("load",):
                duration = row[phase]["wall_s"]
                if type(duration) not in (int, float) or not 0 < duration <= row["worker_wall_s"]:
                    raise ValueError(f"Invalid {phase} wall time")
        if row["signature"]["input"] != fingerprint:
            raise ValueError(f"Wrong input fingerprint in {mode}")
        if not old and row["progress"]["phase"] != "complete":
            raise ValueError(f"Unfinished {mode} worker")
        if (
            mode in ("warmup", "profile", "latency")
            and row["signature"] != run["records"][0]["signature"]
        ):
            raise ValueError(f"Inconsistent {mode} signature")


def _counts(run, s, l, expected, old):
    actual = run["preflight"]["counts"][f"{s}-{l}"]
    if actual != expected or any(type(v) is not int for v in actual.values()):
        raise ValueError(f"Preflight count mismatch at {s}-{l}")
    if old:
        return
    for row in [*run["records"], run["warmup"], run["latency"]]:
        params = row["params"]
        if row["mode"] == "load" or (params["min_support"], params["max_len"]) != (s / 100, l):
            continue
        for key, n in expected.items():
            value = row["progress"]["accepted" if key == "rules" else key]
            if type(value) is not int or value != n:
                raise ValueError(f"Progress mismatch for {key} at {s}-{l}")


def verify(train, report, baseline):
    try:
        _verify(train, report, baseline)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Malformed M03 benchmark report: {exc}") from exc


def _verify(train, report, baseline):
    if train.protocol_id != "warm_topk_v1" or train.dataset_id != "ml1m":
        raise ValueError("Expected ML-1M primary")
    _provenance(report, baseline)
    fingerprint = input_digest(train)
    for run, old in ((baseline, True), (report, False)):
        _layout(train, run, old, fingerprint, report["preflight"])
    bits = [0] * train.mapping.shape[1]
    for u, i in zip(*train.positive.nonzero(), strict=True):
        bits[i] |= 1 << int(u)
    users = [
        int(u) for group, rows in sample_users(train, 4).items() if group != "zero" for u in rows
    ]
    for s in (5, 2, 1):
        stats = {}
        checks, score_hashes = reference(
            train, bits, (len(train.mapping.users) * s + 99) // 100, users, stats
        )
        for l in (2, 3):
            rules, digest = checks[l - 2]
            expected = {**stats, "triples": stats["triples"] if l == 3 else 0, "rules": rules}
            signature = {
                "input": fingerprint,
                "rules": rules,
                "rule_hash": digest,
                "score_top20_hash": score_hashes[l - 2],
            }
            for run, old in ((baseline, True), (report, False)):
                _counts(run, s, l, expected, old)
                for row in run["records"]:
                    params = row["params"]
                    if (params["min_support"], params["max_len"]) == (s / 100, l) and (
                        row["signature"] != signature or type(row["signature"]["rules"]) is not int
                    ):
                        raise ValueError(f"Rule or score mismatch at {s}-{l}")
            print(f"{s}-{l}: {expected} verified", flush=True)


if __name__ == "__main__":
    from movie_rec.data.prepared_io import load_train_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    verify(
        load_train_bundle(args.data),
        json.loads(args.report.read_text(encoding="utf8")),
        json.loads(args.baseline.read_text(encoding="utf8")),
    )
