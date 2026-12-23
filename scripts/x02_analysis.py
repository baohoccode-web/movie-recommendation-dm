"""Summarize frozen X01 results and draw aggregate figures; never score or fit models."""

import hashlib
import json
from pathlib import Path
from statistics import fmean, stdev

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from movie_rec.data.prepared_io import load_train_bundle

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports/figures/x02_ml1m"
MODELS = {
    "pop": "POP",
    "itemcf": "ItemCF",
    "usercf": "UserCF",
    "content": "Content",
    "fpgrowth": "FP-Growth",
    "ease": "EASE",
    "bpr": "BPR-MF",
    "lightgcn": "LightGCN",
}
KS = (5, 10, 20)
METRICS = ("precision", "recall", "ndcg", "novelty")
GROUPS = ("1-20", "21-100", ">100")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def average(values, digits=4):
    values = list(values)
    result = f"{fmean(values):.{digits}f}"
    if len(values) > 1:
        result += f" ± {stdev(values):.{digits}f}"
    return result


def main():
    summary = read_json(ARTIFACTS / "x01-d-20261223/summary.json")
    train = load_train_bundle(ROOT / "data/processed/ml1m/warm_topk_v1")
    positive_count = pd.Series(
        train.activity["user_positive_count"], index=train.mapping.users.raw_ids
    )
    trials = [
        json.loads(line)
        for line in (ARTIFACTS / "x01-b-tv23-20261223/trials.jsonl").read_text().splitlines()
    ]
    gpu = {trial["run"]: trial["gpu_peak_device_mib"] for trial in trials}
    runs = {model: [] for model in MODELS}
    eligible = None
    assert len(summary["successful"]) == 12 and not summary["failures"]
    for row in summary["successful"]:
        test = ROOT / row["test_path"]
        val = test.parent / row["validation_run"]
        tm, vm = read_json(test / "manifest.json"), read_json(val / "manifest.json")
        assert tm["partition"] == "test" and vm["partition"] == "validation"
        assert tm["timing"]["fit_seconds"] is None
        assert tm["data"] == vm["data"]
        assert tm["data"]["processed_fingerprint"] == train.processed_fingerprint
        assert (
            tm["validation_manifest_sha256"]
            == hashlib.sha256((val / "manifest.json").read_bytes()).hexdigest()
        )
        for name in ("metrics.json", "per_user.parquet"):
            assert hashlib.sha256((test / name).read_bytes()).hexdigest() == tm["files"][name]
        metrics = read_json(test / "metrics.json")["by_k"]
        frame = pd.read_parquet(test / "per_user.parquet")
        assert len(frame) == 2970 and set(frame.k) == set(KS)
        for k in KS:
            users = frame[frame.k == k]
            ids = set(users.user_id)
            if eligible is None:
                eligible = ids
            assert len(users) == len(ids) == 990 and ids == eligible
            for key in METRICS:
                assert np.isclose(
                    users[key].mean(), metrics[str(k)]["macro"][key], atol=1e-12, rtol=0
                )
        frame = frame[frame.k == 10].copy()
        frame["activity"] = frame.user_id.map(positive_count)
        assert frame.activity.notna().all() and (frame.activity > 0).all()
        frame["group"] = np.where(
            frame.activity <= 20, GROUPS[0], np.where(frame.activity <= 100, GROUPS[1], GROUPS[2])
        )
        runs[row["model"]].append(
            {
                "seed": row["seed"],
                "metrics": metrics,
                "frame": frame,
                "val_ndcg": read_json(val / "metrics.json")["by_k"]["10"]["macro"]["ndcg"],
                "fit": vm["timing"]["fit_seconds"],
                "val_rss": vm["peak_process_rss_bytes"] / 2**20,
                "gpu": gpu.get(row["validation_run"]),
                "test_rss": tm["peak_process_rss_bytes"] / 2**20,
                "load": tm["timing"]["checkpoint_load_seconds"],
                "recommend": tm["timing"]["recommendation_seconds"],
                "eval": tm["timing"]["evaluation_seconds"],
                "wall": row["wall_seconds"],
                "checkpoint": sum(
                    p.stat().st_size for p in (test / "checkpoint").rglob("*") if p.is_file()
                )
                / 2**20,
            }
        )
    for model, entries in runs.items():
        assert {r["seed"] for r in entries} == (
            {42, 123, 2026} if model in ("bpr", "lightgcn") else {None}
        )

    def values(model, k, section, key):
        return [r["metrics"][str(k)][section][key] for r in runs[model]]

    def macro(model, k, key):
        return fmean(values(model, k, "macro", key))

    def coverage(model, k):
        return fmean(values(model, k, "diagnostics", "catalog_coverage_after_fallback"))

    print("### Final test — ranking, novelty, catalog coverage\n")
    table(
        ["Model", "K", "Precision", "Recall", "NDCG", "Novelty (bit)", "Cov. before", "Cov. after"],
        (
            [
                MODELS[m],
                k,
                *[f"{macro(m, k, key):.6f}" for key in METRICS],
                f"{fmean(values(m, k, 'diagnostics', 'catalog_coverage_before_fallback')):.6f}",
                f"{coverage(m, k):.6f}",
            ]
            for m in MODELS
            for k in KS
        ),
    )

    print("### Final test — score support and fallback\n")
    table(
        [
            "Model",
            "Score coverage",
            "Unsupported pairs",
            "K=5 users/slots",
            "K=10 users/slots",
            "K=20 users/slots",
        ],
        (
            [
                MODELS[m],
                f"{fmean(values(m, 10, 'diagnostics', 'candidate_score_coverage')):.6f}",
                int(fmean(values(m, 10, "diagnostics", "unsupported_candidate_count"))),
                *[
                    f"{int(fmean(values(m, k, 'diagnostics', 'users_with_fallback')))}/"
                    f"{int(fmean(values(m, k, 'diagnostics', 'fallback_recommendation_count')))}"
                    for k in KS
                ],
            ]
            for m in MODELS
        ),
    )

    print("### Cost — selected validation fits and final test inference\n")
    cost_keys = (
        "fit",
        "val_rss",
        "gpu",
        "load",
        "recommend",
        "eval",
        "wall",
        "test_rss",
        "checkpoint",
    )
    table(
        [
            "Model",
            "Fit s (val)",
            "RSS MiB (val)",
            "GPU MiB (sample val)",
            "Load s (test)",
            "Recommend s (test)",
            "Eval s (test)",
            "Wall s (test)",
            "RSS MiB (test)",
            "Checkpoint MiB",
        ],
        (
            [
                MODELS[m],
                *[
                    average([r[key] for r in runs[m]], 3) if runs[m][0][key] is not None else "—"
                    for key in cost_keys
                ],
            ]
            for m in MODELS
        ),
    )

    print("### Validation and final test — NDCG@10 by seed\n")
    table(
        ["Model", "Seed", "Validation", "Final test"],
        (
            [
                MODELS[m],
                r["seed"],
                f"{r['val_ndcg']:.6f}",
                f"{r['metrics']['10']['macro']['ndcg']:.6f}",
            ]
            for m in ("bpr", "lightgcn")
            for r in runs[m]
        ),
    )
    table(
        ["Model", "Validation mean ± SD", "Final test mean ± SD"],
        (
            [
                MODELS[m],
                average([r["val_ndcg"] for r in runs[m]], 6),
                average(values(m, 10, "macro", "ndcg"), 6),
            ]
            for m in ("bpr", "lightgcn")
        ),
    )

    depth_rows = []
    for trial in trials:
        if trial["model"] == "lightgcn" and trial["seed"] == 42:
            path = ARTIFACTS / "ml1m/warm_topk_v1/lightgcn" / trial["run"] / "metrics.json"
            metric = read_json(path)["by_k"]["10"]
            depth_rows.append(
                (
                    trial["params"]["layers"],
                    metric["macro"]["ndcg"],
                    metric["macro"]["recall"],
                    metric["macro"]["novelty"],
                    metric["diagnostics"]["catalog_coverage_after_fallback"],
                    trial["fit"],
                )
            )
    depth_rows.sort()
    assert [r[0] for r in depth_rows] == [1, 2, 3]
    print("### Validation — LightGCN depth on the official D03 bundle, seed 42\n")
    table(
        ["Layers", "NDCG@10", "Recall@10", "Novelty@10", "Coverage@10", "Fit s"],
        ([r[0], *[f"{value:.6f}" for value in r[1:]]] for r in depth_rows),
    )

    def cohort(model, group, key):
        return fmean(r["frame"][r["frame"].group == group][key].mean() for r in runs[model])

    sizes = {group: int((runs["pop"][0]["frame"].group == group).sum()) for group in GROUPS}
    print("### Final test — user activity, K=10\n")
    table(
        ["Model", "Train positive count", "Users", "Precision", "Recall", "NDCG", "Novelty (bit)"],
        (
            [MODELS[m], group, sizes[group], *[f"{cohort(m, group, key):.6f}" for key in METRICS]]
            for m in MODELS
            for group in GROUPS
        ),
    )
    counts = train.activity["item_positive_count"]
    head = int(np.ceil(len(counts) * 0.1))
    print(
        f"Train catalog: {len(counts)} items, {int((counts == 0).sum())} zero-positive; "
        f"top {head} items have {sum(sorted(counts)[-head:]) / sum(counts):.6%} of train positives."
    )

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(parents=True, exist_ok=True)
    order = sorted(MODELS, key=lambda m: macro(m, 10, "ndcg"), reverse=True)
    labels = [MODELS[m] for m in order]
    colors = ("#337D9D", "#173B63", "#76A88C")
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    for i, k in enumerate(KS):
        ax.bar(
            x + (i - 1) * 0.25,
            [macro(m, k, "ndcg") for m in order],
            width=0.25,
            color=colors[i],
            label=f"K={k}",
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("NDCG (macro)")
    ax.set_title("Final test · ranking quality across K · 990 eligible users")
    ax.legend()
    ax.set_ylim(0, 0.29)
    fig.savefig(FIGURES / "01_ranking.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, layout="constrained")
    for ax, xlabel, xs in zip(
        axes,
        ("Catalog coverage (%)", "Novelty (bit)"),
        ([100 * coverage(m, 10) for m in order], [macro(m, 10, "novelty") for m in order]),
        strict=True,
    ):
        ax.barh(x, xs, color=colors[1], height=0.65)
        ax.set_xlabel(xlabel)
        ax.set_xlim(left=0)
    axes[0].set_yticks(x, [f"{MODELS[m]}   {macro(m, 10, 'ndcg'):.4f}" for m in order])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Model and NDCG@10")
    fig.suptitle("Final test @10 · catalog reach and novelty, ordered by NDCG")
    fig.savefig(FIGURES / "02_tradeoff.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    for i, group in enumerate(GROUPS):
        ax.bar(
            x + (i - 1) * 0.25,
            [cohort(m, group, "ndcg") for m in order],
            width=0.25,
            color=colors[i],
            label=f"{group} positives (n={sizes[group]})",
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("NDCG@10 (macro)")
    ax.set_title("Final test · ranking by train-positive activity")
    ax.set_ylim(0, 0.38)
    ax.legend()
    fig.savefig(FIGURES / "03_activity.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].plot([r[0] for r in depth_rows], [r[1] for r in depth_rows], "o-", color=colors[1])
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xlabel("LightGCN layers")
    axes[0].set_title("Validation · D03, seed 42")
    axes[0].set_ylabel("NDCG@10")
    for model, color in zip(("bpr", "lightgcn"), colors[:2], strict=True):
        axes[1].plot(
            [str(r["seed"]) for r in runs[model]],
            values(model, 10, "macro", "ndcg"),
            "o",
            label=MODELS[model],
            color=color,
        )
    axes[1].set_title("Final test · frozen models, three seeds")
    axes[1].set_xlabel("Seed")
    axes[1].set_ylabel("NDCG@10")
    axes[1].legend()
    fig.savefig(FIGURES / "04_neural.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
