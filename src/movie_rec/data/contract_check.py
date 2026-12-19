"""Read-only D04 compatibility smoke checks for the seven planned model inputs."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from movie_rec.contracts import (
    CONTRACT_VERSION,
    ContractError,
    require_bundle_metadata,
    require_compatible_bundles,
)
from movie_rec.data.negative_sampling import NegativeSampler
from movie_rec.data.preparation import GENRE_LABELS, EvaluationBundle, TrainBundle
from movie_rec.data.prepared_io import load_evaluation_bundle, load_train_bundle


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _check_csr(matrix: csr_matrix, shape: tuple[int, int], dtype, name: str) -> None:
    _require(
        isinstance(matrix, csr_matrix)
        and matrix.shape == shape
        and matrix.dtype == dtype
        and matrix.has_canonical_format,
        f"Invalid {name} CSR contract.",
    )
    if dtype == np.uint8:
        _require(bool((matrix.data == 1).all()), f"{name} must contain binary nonzero entries.")


def check_model_inputs(train: TrainBundle) -> dict:
    """Verify common data semantics without invoking any model algorithm."""
    metadata = require_bundle_metadata(train)
    users, items = train.mapping.shape
    shape = users, items
    rows, cols, ratings = train.ratings.user_index, train.ratings.item_index, train.ratings.rating
    _require(users > 0 and items > 0, "Empty training axes.")
    for name, dtype in (("explicit", np.float32), ("observed", np.uint8), ("positive", np.uint8)):
        _check_csr(getattr(train, name), shape, dtype, name)
    _require(
        np.array_equal(np.unique(train.ratings.user_id), train.mapping.users.raw_ids)
        and np.array_equal(np.unique(train.ratings.item_id), train.mapping.items.raw_ids)
        and np.array_equal(train.mapping.users.decode(rows), train.ratings.user_id)
        and np.array_equal(train.mapping.items.decode(cols), train.ratings.item_id),
        "Train mapping is not a roundtrip of observed train IDs.",
    )
    _require(
        train.explicit.nnz == train.observed.nnz == len(ratings)
        and ratings.dtype == np.float32
        and bool(np.isfinite(ratings).all())
        and bool(((ratings >= 1) & (ratings <= 5)).all())
        and np.array_equal(np.asarray(train.explicit[rows, cols]).ravel(), ratings)
        and bool((np.asarray(train.observed[rows, cols]) == 1).all()),
        "Explicit/observed train values disagree.",
    )
    positive_mask = ratings >= train.threshold
    _require(
        train.positive.nnz == int(positive_mask.sum())
        and np.array_equal(np.asarray(train.positive[rows, cols]).ravel(), positive_mask),
        "Positive matrix disagrees with threshold.",
    )
    expected_activity = {
        "user_observed_count": np.diff(train.observed.indptr),
        "user_positive_count": np.diff(train.positive.indptr),
        "item_observed_count": np.bincount(train.observed.indices, minlength=items),
        "item_positive_count": np.bincount(train.positive.indices, minlength=items),
    }
    for name, expected in expected_activity.items():
        _require(
            train.activity[name].dtype == np.int64
            and np.array_equal(train.activity[name], expected),
            f"Train activity is misaligned: {name}",
        )
    _require(
        np.array_equal(train.popularity, expected_activity["item_positive_count"]),
        "Train positive popularity differs.",
    )

    feature_shape = (items, len(GENRE_LABELS))
    profile_shape = (users, len(GENRE_LABELS))
    _require(
        train.item_genres.shape == feature_shape
        and train.item_genres.dtype == np.uint8
        and train.user_genre_profiles.shape == profile_shape
        and train.user_genre_profiles.dtype == np.float32,
        "Content feature shapes or dtypes disagree.",
    )
    _require(
        [int(movie["item_id"]) for movie in train.movies] == list(train.catalog_ids),
        "Movie metadata is not aligned with train IDs.",
    )
    label_index = {name: index for index, name in enumerate(GENRE_LABELS)}
    expected_genres = np.zeros(feature_shape, dtype=np.uint8)
    for index, movie in enumerate(train.movies):
        for genre in movie["genres"]:
            expected_genres[index, label_index[genre]] = 1
    _require(
        np.array_equal(expected_genres, train.item_genres),
        "Genre features disagree with train catalog.",
    )
    counts = expected_activity["user_positive_count"][:, None]
    sums = train.positive.astype(np.float32) @ expected_genres.astype(np.float32)
    profiles = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    _require(
        np.array_equal(profiles, train.user_genre_profiles),
        "Train positive content profiles disagree.",
    )

    basket_sizes = [len(train.positive_basket(user)) for user in range(users)]
    _require(
        np.array_equal(basket_sizes, expected_activity["user_positive_count"]),
        "FP-Growth basket sizes disagree.",
    )
    pairs = train.positive_pairs
    _require(
        pairs.shape == (train.positive.nnz, 2)
        and pairs.dtype == np.int64
        and np.array_equal(pairs, np.column_stack(train.positive.nonzero())),
        "Positive pair indices misaligned.",
    )
    graph = train.graph_edges()
    _require(
        graph.shape == (2, len(pairs))
        and graph.dtype == np.int64
        and np.array_equal(graph[0], pairs[:, 0])
        and np.array_equal(graph[1], users + pairs[:, 1]),
        "Bipartite graph node mapping disagrees.",
    )

    sample_count = 0
    if len(pairs):
        u, i = map(int, pairs[0])
        a = NegativeSampler(train, seed=42).sample_for_pair(u, i, count=8)
        b = NegativeSampler(train, seed=42).sample_for_pair(u, i, count=8)
        pool = train.negative_pool(u)
        _require(
            np.array_equal(a, b)
            and bool(np.isin(a, pool).all())
            and len(a) == (8 if len(pool) else 0),
            "Train-only negative sampling smoke check failed.",
        )
        sample_count = len(a)
    zero_users = int((expected_activity["user_positive_count"] == 0).sum())
    zero_items = int((expected_activity["item_positive_count"] == 0).sum())
    return {
        "contract_version": CONTRACT_VERSION,
        "data": asdict(metadata),
        "train_shape": list(shape),
        "zero_positive_users": zero_users,
        "zero_positive_items": zero_items,
        "methods": {
            "most_popular": {
                "status": "pass",
                "popularity_shape": [items],
                "positive_count": int(train.popularity.sum()),
            },
            "itemcf": {
                "status": "pass",
                "csr_shape": list(shape),
                "explicit_nnz": int(train.explicit.nnz),
                "positive_nnz": int(train.positive.nnz),
            },
            "content": {
                "status": "pass",
                "genre_shape": list(feature_shape),
                "profile_shape": list(profile_shape),
            },
            "fp_growth": {
                "status": "pass",
                "baskets": users,
                "empty_baskets": zero_users,
                "total_positive_items": sum(basket_sizes),
            },
            "bpr_mf": {
                "status": "pass",
                "positive_pairs": len(pairs),
                "seeded_sample_size": sample_count,
            },
            "ease": {
                "status": "pass",
                "binary_csr_shape": list(shape),
                "positive_nnz": int(train.positive.nnz),
            },
            "lightgcn": {
                "status": "pass",
                "nodes": users + items,
                "edges": graph.shape[1],
                "item_node_offset": users,
            },
        },
    }


def check_evaluation_inputs(train: TrainBundle, evaluation: EvaluationBundle) -> dict:
    """Check raw-ID candidate/relevant boundary, without scoring held-out data."""
    require_compatible_bundles(train, evaluation)
    _check_csr(evaluation.prior_observed, train.mapping.shape, np.uint8, "prior observed")
    _check_csr(evaluation.relevant, train.mapping.shape, np.uint8, "relevant")
    if evaluation.name == "validation":
        _require(
            (evaluation.prior_observed != train.observed).nnz == 0,
            "Validation history is not train-only.",
        )
    _require(
        evaluation.prior_observed.multiply(train.observed).nnz == train.observed.nnz,
        "Prior-observed matrix omits a train rating.",
    )
    _require(
        evaluation.candidate_catalog_ids == train.catalog_ids,
        "Candidate catalog differs from train mapping.",
    )
    ratings = evaluation.ratings
    known_positive = ~(ratings.unknown_user | ratings.unknown_item) & (
        ratings.rating >= train.threshold
    )
    rows, cols = ratings.user_index[known_positive], ratings.item_index[known_positive]
    prior = (
        np.asarray(evaluation.prior_observed[rows, cols]).ravel()
        if len(rows)
        else np.empty(0, dtype=np.uint8)
    )
    eligible_pairs = (train.activity["user_positive_count"][rows] > 0) & (prior == 0)
    expected = set(zip(rows[eligible_pairs].tolist(), cols[eligible_pairs].tolist(), strict=True))
    _require(
        expected == set(zip(*evaluation.relevant.nonzero(), strict=True)),
        "Relevant pairs disagree with held-out positives and prior observations.",
    )
    _require(
        np.array_equal(
            evaluation.eligible_users, np.flatnonzero(np.diff(evaluation.relevant.indptr))
        ),
        "Eligible users disagree with relevant rows.",
    )
    catalog = set(train.catalog_ids)
    candidates = relevant = 0
    for user in evaluation.eligible_user_ids:
        candidate_ids = set(evaluation.candidate_ids(user))
        relevant_ids = set(evaluation.relevant_ids(user))
        prior = set(evaluation.prior_observed_ids(user))
        index = int(train.mapping.users.encode(user))
        _require(
            candidate_ids == catalog - prior
            and bool(relevant_ids)
            and relevant_ids <= candidate_ids
            and train.activity["user_positive_count"][index] > 0,
            "Candidate eligibility, relevant set or positive history disagrees.",
        )
        candidates += len(candidate_ids)
        relevant += len(relevant_ids)
    _require(
        candidates == evaluation.statistics["total_candidate_scores"]
        and relevant == evaluation.statistics["eligible_relevant_pairs"]
        and len(evaluation.eligible_user_ids) == evaluation.statistics["eligible_users"],
        "Evaluation aggregates disagree with bundle.",
    )
    return {
        "status": "pass",
        "partition": evaluation.name,
        "eligible_users": len(evaluation.eligible_user_ids),
        "catalog_items": len(catalog),
        "candidate_entries": candidates,
        "relevant_pairs": relevant,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON report")
    args = parser.parse_args()
    try:
        results = []
        for directory in args.bundles:
            train = load_train_bundle(directory)
            validation = load_evaluation_bundle(directory, "validation")
            result = check_model_inputs(train)
            result["validation"] = check_evaluation_inputs(train, validation)
            results.append(result)
        serialized = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        print(serialized, end="")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"D04: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
