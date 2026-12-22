"""Exercise the full report verifier with in-memory benchmark fixtures."""

import importlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from movie_rec.data.preparation import IndexMapping, IndexMappings
from movie_rec.data.prepared_io import array_fingerprint


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    v = importlib.import_module("verify_fpgrowth_benchmark")
    # ABC, ABC, AB, C. All sets frequent at all three support levels.
    x = csr_matrix([[1, 1, 1], [1, 1, 1], [1, 1, 0], [0, 0, 1]], dtype=np.uint8)
    ids = np.array([10, 20, 30, 40])
    items = np.array([101, 202, 303])
    train = SimpleNamespace(
        dataset_id="ml1m",
        protocol_id="warm_topk_v1",
        processed_fingerprint="toy",
        metadata=SimpleNamespace(train_split_fingerprint="split"),
        mapping=IndexMappings(IndexMapping(ids), IndexMapping(items)),
        positive=x,
        observed=x,
        catalog_ids=tuple(items.tolist()),
        popularity=np.array([3, 3, 3]),
    )
    fingerprint = array_fingerprint(
        {
            "users": ids,
            "items": items,
            "shape": np.array(x.shape, dtype=np.int64),
            "indices": x.indices.astype(np.int64),
            "indptr": x.indptr.astype(np.int64),
            "data": x.data,
        }
    )
    checks, scores = v.reference(train, [7, 7, 11], 1, [2, 3])
    plan = [(5, 2, 5), (2, 2, 1), (1, 2, 1), (5, 3, 3), (2, 3, 1), (1, 3, 1)]

    def report(old):
        worker = {
            "version": "2",
            "train": "split",
            "processed": "toy",
            "numpy": "2",
            "scipy": "1",
            "worker_wall_s": 1.0,
            "worker_peak": 100,
            "available_bytes": 10 * 1024**3,
            "rss_limit": 7 * 1024**3,
        }
        if not old:
            worker["pandas"] = "3"
        records = []
        counts = {}
        for s, l, n in plan:
            rules, digest = checks[l - 2]
            counts[f"{s}-{l}"] = {"singles": 3, "pairs": 3, "triples": int(l == 3), "rules": rules}
            if old and (s, l) == (1, 3):
                continue
            for mode in ["fit", "load"] * n:
                row = {
                    **worker,
                    "mode": mode,
                    mode: {"wall_s": 0.5},
                    "params": {"min_support": s / 100, "min_confidence": 0.3, "max_len": l},
                    "signature": {
                        "rules": rules,
                        "rule_hash": digest,
                        "score_top20_hash": scores[l - 2],
                        "input": fingerprint,
                    },
                }
                if mode == "fit":
                    row["save"] = {"wall_s": 0.1}
                if not old:
                    row["progress"] = {"phase": "complete"}
                    if mode == "fit":
                        row["progress"].update(
                            singles=3, pairs=3, triples=int(l == 3), accepted=rules
                        )
                records.append(row)
        result = {
            "records": records,
            "active": None,
            "created": "2026-12-21T21:00:00+00:00" if old else "2026-12-21T22:00:00+00:00",
            "head": "4dac48e0370626d8bd3820fc0a01b0d4243fdbba"
            if old
            else "571f5d07d8b5e86455646624d887e4d1a356eb5f",
            "timeout_s": 900,
            "reserve": 2 * 1024**3,
            "seed": 42,
            "threads": 1,
            "ram": 16 * 1024**3,
            "cpu": "cpu",
            "os": "os",
            "cores": 8,
            "python": "3",
            "psutil": "7",
            "sha256": v.SHARED_SOURCES.copy(),
            "preflight": {
                **worker,
                "mode": "preflight",
                "params": records[0]["params"].copy(),
                "counts": counts,
            },
        }
        result["sha256"].update(
            {
                "fpgrowth.py": "7b5a17b47f966c22993b56e41e074e42ed3cb445d44e525da8d6280fde9bdf44"
                if old
                else "265e893313a62f65abbb6218d4c5607b39ea456319bd04d8857e882f40b47809",
                "benchmark_fpgrowth_train.py": "662762dbe9c9063cceed148228027f421700da5c4469a221c4fa42a741f7870e"
                if old
                else "e84101fe5d80068ebae7e0d8f37444023a688bb856f22029c50c41e58b2d7016",
            }
        )
        for mode in ("warmup", "latency", "profile"):
            result[mode] = deepcopy(records[0])
            result[mode]["mode"] = mode
        if old:
            result.update(active=["fit", 1, 3], error="timeout: peak=123, limit=456")
        return result

    return v, train, report(False), report(True)


def test_valid(evidence):
    v, t, new, old = evidence
    v.verify(t, new, old)


@pytest.mark.parametrize(
    "issue",
    [
        "input",
        "train",
        "processed",
        "protocol",
        "version",
        "seed",
        "source",
        "config",
        "environment",
        "active",
        "failed",
        "same",
        "missing_old",
        "missing_fit",
        "missing_load",
        "old_order",
        "extra",
        "wrong_timeout",
        "old_error",
        "wrong_grid",
        "pairs",
        "triples",
        "singles",
        "accepted",
        "rules",
        "score",
        "digest",
        "preflight",
        "both_counts",
        "both_config",
        "missing_timing",
        "nan_time",
        "missing_save",
        "wrong_baseline_source",
        "invalid_timestamp",
        "old_load",
        "bad_order",
        "bad_preflight",
        "wrong_phase",
        "other_worker",
        "bad_budget",
    ],
)
def test_reject_invalid_evidence(evidence, issue):
    v, t, new, old = evidence
    row = new["records"][-2]
    if issue == "both_config":
        for run in (old, new):
            run["sha256"]["fpgrowth.json"] = "1" * 64
    if issue == "missing_timing":
        del row["fit"]
    if issue == "nan_time":
        row["fit"]["wall_s"] = float("nan")
    if issue == "missing_save":
        del row["save"]
    if issue == "wrong_baseline_source":
        old["sha256"]["benchmark_fpgrowth_train.py"] = "0" * 64
    if issue == "invalid_timestamp":
        new["created"] = "invalid"
    if issue == "old_load":
        old["records"].pop()
    if issue == "bad_order":
        new["records"].reverse()
    if issue == "bad_preflight":
        del new["preflight"]["counts"]["5-2"]
    if issue == "input":
        for r in new["records"][-2:]:
            r["signature"]["input"] = "forged"
    if issue == "train":
        row["train"] = "other"
    if issue == "processed":
        row["processed"] = "other"
    if issue == "protocol":
        t.protocol_id = "other"
    if issue == "version":
        row["version"] = "1"
    if issue == "seed":
        new["seed"] = 0
    if issue == "source":
        new["sha256"]["fpgrowth.py"] = "0" * 64
    if issue == "config":
        old["sha256"]["fpgrowth.json"] = "0" * 64
    if issue == "environment":
        row["numpy"] = "1"
    if issue == "active":
        new["active"] = ["load", 1, 3]
    if issue == "failed":
        new["error"] = "aborted"
    if issue == "same":
        old = deepcopy(new)
    if issue == "missing_old":
        del old["records"][:9]
    if issue == "missing_fit":
        del new["records"][0]
    if issue == "missing_load":
        new["records"].pop()
    if issue == "old_order":
        old["records"][:2] = reversed(old["records"][:2])
    if issue == "extra":
        new["records"].append({**row, "params": {}})
    if issue == "wrong_timeout":
        old["active"] = ["load", 1, 3]
    if issue == "old_error":
        old["error"] = "rss: peak=123, limit=456"
    if issue == "wrong_grid":
        old["records"][0]["params"]["min_support"] = 0.99
    if issue in ("pairs", "triples", "singles", "accepted"):
        row["progress"][issue] = 0
    if issue == "rules":
        row["signature"]["rules"] = 0
    if issue in ("score", "digest"):
        for r in new["records"][-2:]:
            r["signature"]["rule_hash" if issue == "digest" else "score_top20_hash"] = "0" * 64
    if issue == "preflight":
        old["preflight"]["counts"]["1-3"]["pairs"] = 0
    if issue == "both_counts":
        for r in [old, new]:
            r["preflight"]["counts"]["1-3"]["triples"] = 0
        row["progress"]["triples"] = 0
    if issue == "wrong_phase":
        row["progress"]["phase"] = "mining"
    if issue == "other_worker":
        new["profile"]["signature"]["input"] = "bad"
    if issue == "bad_budget":
        row["worker_wall_s"] = 1000
    with pytest.raises(ValueError):
        v.verify(t, new, old)
