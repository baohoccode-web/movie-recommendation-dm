"""Bounded FP-growth on positive train baskets (Han et al., 2004).

The adapter returns only rule-supported scores. D04 owns ranking and fallback.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite
from numbers import Integral
from pathlib import Path
from typing import Self
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix

from movie_rec.contracts import (
    ContractError,
    ModelArtifactMetadata,
    ModelCapabilities,
    UnknownEntityError,
)
from movie_rec.data.preparation import IndexMapping, IndexMappings, TrainBundle
from movie_rec.data.prepared_io import array_fingerprint

Items = tuple[int, ...]
WeightedPath = tuple[Items, int]


@dataclass(slots=True, eq=False)
class _Node:
    item: int
    parent: _Node | None
    count: int = 0


class _Tree:
    """Header lists retain parent paths. Child lookup is needed only during insertion."""

    def __init__(self, rows: Sequence[WeightedPath], minimum: int):
        self.minimum = minimum
        totals = Counter()
        for row, weight in rows:
            for item in row:
                totals[item] += weight
        self.counts = {i: n for i, n in totals.items() if n >= minimum}
        self.order = tuple(sorted(self.counts, key=lambda i: (-self.counts[i], i)))
        rank = {i: k for k, i in enumerate(self.order)}
        self.header = {i: [] for i in self.order}
        children = {}
        for row, weight in rows:
            parent = None
            for item in sorted((i for i in row if i in rank), key=rank.__getitem__):
                node = children.get((parent, item))
                if node is None:
                    node = children[parent, item] = _Node(item, parent)
                    self.header[item].append(node)
                node.count += weight
                parent = node

    def paths(self, item: int) -> Iterator[WeightedPath]:
        for node in self.header[item]:
            prefix = []
            parent = node.parent
            while parent is not None:
                prefix.append(parent.item)
                parent = parent.parent
            if prefix:
                yield tuple(reversed(prefix)), node.count

    def _last_extensions(self, item: int, group: Items) -> Iterator[WeightedPath]:
        """Count the last projection directly. No deeper prefix order is needed."""
        totals: dict[int, int] = {}
        for node in self.header[item]:
            weight = node.count
            parent = node.parent
            while parent is not None:
                ancestor = parent.item
                totals[ancestor] = totals.get(ancestor, 0) + weight
                parent = parent.parent
        # Preserve the reverse header order of a fully constructed conditional tree.
        frequent = (i for i, n in totals.items() if n >= self.minimum)
        for i in sorted(frequent, key=lambda i: (totals[i], -i)):
            yield tuple(sorted((*group, i))), totals[i]

    def mine(self, limit: int, suffix: Items = ()) -> Iterator[WeightedPath]:
        for item in reversed(self.order):
            group = tuple(sorted((*suffix, item)))
            yield group, self.counts[item]
            if len(group) + 1 == limit:
                yield from self._last_extensions(item, group)
            elif len(group) < limit:
                # Use the original absolute threshold, even for tiny projections.
                yield from _Tree(list(self.paths(item)), self.minimum).mine(limit, group)


@dataclass(frozen=True, slots=True)
class _Rule:
    target: int
    hits: int
    denominator: int

    def beats(self, other: _Rule) -> bool:
        delta = self.hits * other.denominator - other.hits * self.denominator
        return delta > 0 or (delta == 0 and self.hits > other.hits)


@dataclass(frozen=True)
class _History:
    """Owned, validated training inputs shared by mining, scoring and persistence."""

    mapping: IndexMappings
    positive: csr_matrix
    popularity: np.ndarray

    def positive_basket(self, user: int) -> np.ndarray:
        start, end = self.positive.indptr[user : user + 2]
        return self.positive.indices[start:end]

    def fingerprint(self) -> str:
        x = self.positive
        return array_fingerprint(
            {
                "users": self.mapping.users.raw_ids,
                "items": self.mapping.items.raw_ids,
                "shape": np.asarray(x.shape, dtype=np.int64),
                "indptr": x.indptr.astype(np.int64, copy=False),
                "indices": x.indices.astype(np.int64, copy=False),
                "data": x.data,
            }
        )

    def user_masks(self, minimum: int) -> dict[int, int]:
        """One bit per positive user, only for items eligible for a retained rule."""
        masks = {int(i): 0 for i in np.flatnonzero(self.popularity >= minimum)}
        for u in range(self.mapping.shape[0]):
            bit = 1 << u
            for i in map(int, self.positive_basket(u)):
                if i in masks:
                    masks[i] |= bit
        return masks


def _snapshot(train: TrainBundle) -> _History:
    if (
        not isinstance(train, TrainBundle)
        or not isinstance(train.mapping, IndexMappings)
        or not isinstance(train.mapping.users, IndexMapping)
        or not isinstance(train.mapping.items, IndexMapping)
        or not isinstance(train.activity, dict)
    ):
        raise ContractError("Expected D04 train mappings and activity")
    try:
        mapping = IndexMappings(
            IndexMapping(train.mapping.users.raw_ids), IndexMapping(train.mapping.items.raw_ids)
        )
    except (TypeError, ValueError) as exc:
        raise ContractError("Invalid train mapping") from exc
    n, k = mapping.shape
    x = train.positive
    if (
        min(n, k) <= 0
        or not isinstance(x, csr_matrix)
        or x.shape != (n, k)
        or x.dtype != np.uint8
        or x.data.ndim != 1
        or x.indices.shape != x.data.shape
        or x.indptr.shape != (n + 1,)
        or x.indices.dtype.kind != "i"
        or x.indptr.dtype.kind != "i"
        or x.indptr[0] != 0
        or x.indptr[-1] != len(x.data)
        or np.any(x.indptr[1:] < x.indptr[:-1])
        or np.any(x.data != 1)
        or np.any(x.indices < 0)
        or np.any(x.indices >= k)
    ):
        raise ContractError("Invalid binary positive CSR")
    # Construct fresh buffers and flags: cached canonicality can outlive caller edits.
    history = csr_matrix((x.data, x.indices, x.indptr), shape=x.shape, copy=True)
    if not history.has_canonical_format:
        raise ContractError("Positive items must be sorted and unique")
    popularity = np.bincount(history.indices, minlength=k).astype(np.int64, copy=False)
    for name, expected in (
        ("user_positive_count", np.diff(history.indptr)),
        ("item_positive_count", popularity),
    ):
        actual = train.activity.get(name)
        if (
            not isinstance(actual, np.ndarray)
            or actual.dtype != np.int64
            or not np.array_equal(actual, expected)
        ):
            raise ContractError(f"Invalid train {name}")
    for buf in (history.data, history.indices, history.indptr, popularity):
        buf.setflags(write=False)
    return _History(mapping, history, popularity)


@dataclass(frozen=True)
class _State:
    train: _History
    metadata: ModelArtifactMetadata
    singles: dict[int, list[_Rule]]
    pairs: dict[int, dict[int, list[_Rule]]]
    users: dict[int, int]
    items: dict[int, int]

    def rows(self, size: int):
        if size == 1:
            for i in sorted(self.singles):
                for rule in self.singles[i]:
                    yield (i, rule.target, rule.hits, rule.denominator)
        else:
            for i in sorted(self.pairs):
                for j in sorted(self.pairs[i]):
                    for rule in self.pairs[i][j]:
                        yield (i, j, rule.target, rule.hits, rule.denominator)


def _index(raw: int, mapping: dict[int, int]) -> int:
    if isinstance(raw, bool) or not isinstance(raw, Integral):
        raise TypeError("Raw IDs must be integers")
    try:
        return mapping[int(raw)]
    except KeyError as exc:
        raise UnknownEntityError(f"Unknown raw ID {raw}") from exc


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FPGrowth:
    """Mine one-target rules of length two or three. Thresholds are inclusive."""

    model_id = "fpgrowth"
    model_version = "2"
    # Optional aggregate-only observer for the train benchmark.
    _progress = None
    capabilities = ModelCapabilities(False)

    def __init__(self, min_support: float = 0.05, min_confidence: float = 0.3, max_len: int = 2):
        for value in (min_support, min_confidence):
            if type(value) not in (int, float) or not 0 < value <= 1 or not isfinite(value):
                raise ValueError("Thresholds must be finite numbers in (0, 1]")
        if type(max_len) is not int or max_len not in (2, 3):
            raise ValueError("max_len must be 2 or 3")
        self._support = Fraction(str(min_support))
        self._confidence = Fraction(str(min_confidence))
        self._length = max_len
        self._state: _State | None = None

    @property
    def params(self) -> dict:
        return {
            "min_support": float(self._support),
            "min_confidence": float(self._confidence),
            "max_len": self._length,
        }

    def _fitted(self) -> _State:
        if self._state is None:
            raise ContractError("FP-Growth must be fitted first")
        return self._state

    @property
    def model_metadata(self) -> ModelArtifactMetadata:
        return self._fitted().metadata

    @property
    def rule_count(self) -> int:
        state = self._fitted()
        return sum(map(len, state.singles.values())) + sum(
            len(rules) for group in state.pairs.values() for rules in group.values()
        )

    def _passes(self, hits: int, total: int) -> bool:
        return hits * self._confidence.denominator >= total * self._confidence.numerator

    def _rules(self, train: _History):
        n, _ = train.mapping.shape
        if not n:
            raise ContractError("Empty user mapping")
        progress = self._progress
        if progress:
            progress("baskets")
        rows = [(tuple(map(int, train.positive_basket(u))), 1) for u in range(n)]
        if progress:
            progress("root")
        tree = _Tree(rows, ceil(n * self._support))
        del rows
        counts = {}
        if progress:
            progress("mining", singles=len(tree.order), pairs=0, triples=0)
        pairs = triples = 0
        for group, hits in tree.mine(self._length):
            if group in counts:
                raise ContractError("Repeated frequent set")
            counts[group] = hits
            if progress:
                pairs += len(group) == 2
                triples += len(group) == 3
                if len(group) == 1 or len(counts) % 16384 == 0:
                    progress("mining", pairs=pairs, triples=triples)
        del tree
        accepted = 0
        if progress:
            progress("rules", pairs=pairs, triples=triples, accepted=0)
        for group, hits in counts.items():
            if len(group) == 1:
                continue
            for target in group:
                left = tuple(i for i in group if i != target)
                total = counts[left]
                if self._passes(hits, total):
                    if progress:
                        accepted += 1
                        if accepted % 65536 == 0:
                            progress("rules", accepted=accepted)
                    yield left, _Rule(target, hits, total)
        if progress:
            progress("sort_index", accepted=accepted)

    def _build(self, train: _History, metadata, rules) -> _State:
        singles = defaultdict(list)
        pairs = {}
        for left, rule in rules:
            if len(left) == 1:
                singles[left[0]].append(rule)
            else:
                pairs.setdefault(left[0], {}).setdefault(left[1], []).append(rule)
        for group in (singles, *pairs.values()):
            for values in group.values():
                values.sort(key=lambda rule: rule.target)
        users = {int(v): i for i, v in enumerate(train.mapping.users.raw_ids)}
        items = {int(v): i for i, v in enumerate(train.mapping.items.raw_ids)}
        return _State(train, metadata, dict(singles), pairs, users, items)

    def fit(self, train: TrainBundle) -> None:
        history = _snapshot(train)
        metadata = ModelArtifactMetadata.from_train(self.model_id, self.model_version, train)
        self._state = self._build(history, metadata, self._rules(history))

    def score(self, user_id: int, candidate_ids: Sequence[int]) -> dict[int, float]:
        state = self._fitted()
        user = _index(user_id, state.users)
        candidates = {_index(i, state.items) for i in candidate_ids}
        history = set(map(int, state.train.positive_basket(user)))
        best: dict[int, _Rule] = {}

        def consider(rules):
            for rule in rules:
                j = rule.target
                if j in candidates and (j not in best or rule.beats(best[j])):
                    best[j] = rule

        # Stable traversal resolves remaining ties by shorter, then lexical antecedent.
        ordered = sorted(history)
        for i in ordered:
            consider(state.singles.get(i, ()))
        for i in ordered:
            for j in sorted(state.pairs.get(i, {})):
                if j in history:
                    consider(state.pairs[i][j])
        raw = state.train.mapping.items.raw_ids
        return {int(raw[i]): r.hits / r.denominator for i, r in best.items()}

    def save(self, directory: Path) -> None:
        state = self._fitted()
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError("Checkpoint directory must be empty")
        path = directory / "rules.npz"
        with path.open("xb") as stream:
            np.savez(
                stream,
                counts=state.train.popularity,
                params=np.array(list(self.params.values()), dtype=np.float64),
                singles=np.fromiter(state.rows(1), dtype=(np.int64, 4)),
                pairs=np.fromiter(state.rows(2), dtype=(np.int64, 5)),
            )
        config = {
            "version": self.model_version,
            "params": self.params,
            "users": len(state.users),
            "rule_count": self.rule_count,
            "input_fingerprint": state.train.fingerprint(),
            "sha256": _digest(path),
        }
        with (directory / "fpgrowth.json").open("x", encoding="utf-8") as stream:
            json.dump(config, stream, sort_keys=True, allow_nan=False)
        state.metadata.save(directory / "model_metadata.json")

    def _checked_rules(self, archive, train: _History):
        n, k = train.mapping.shape
        minimum = ceil(n * self._support)
        if sorted(archive.files) != ["counts", "pairs", "params", "singles"]:
            raise ContractError("Invalid checkpoint arrays")
        params = archive["params"]
        if params.dtype != np.float64 or not np.array_equal(params, list(self.params.values())):
            raise ContractError("Checkpoint parameters differ")
        counts = archive["counts"]
        if counts.dtype != np.int64 or not np.array_equal(counts, train.popularity):
            raise ContractError("Checkpoint singleton counts differ")
        seen = {(i,): v for i, v in enumerate(counts.tolist())}
        masks = train.user_masks(minimum)

        def check(group, value):
            if not minimum <= value <= n or seen.get(group, value) != value:
                raise ContractError("Inconsistent itemset count")
            if group not in seen:
                common = masks.get(group[0], 0)
                for i in group[1:]:
                    common &= masks.get(i, 0)
                if common.bit_count() != value:
                    raise ContractError("Rule count disagrees with positive history")
                seen[group] = value

        for size, key in [(1, "singles"), (2, "pairs")]:
            table = archive[key]
            if table.dtype != np.int64 or table.ndim != 2 or table.shape[1] != size + 3:
                raise ContractError("Invalid rule array")
            if len(table) and size >= self._length:
                raise ContractError("Rules exceed max_len")
            previous = ()
            for row in table:
                values = tuple(map(int, row))
                left = values[:size]
                target, hits, total = values[size:]
                identity = left + (target,)
                group = tuple(sorted(identity))
                if (
                    group[0] < 0
                    or group[-1] >= k
                    or len(set(group)) != len(group)
                    or left != tuple(sorted(left))
                    or identity <= previous
                ):
                    raise ContractError("Invalid or duplicate rule")
                previous = identity
                check(left, total)
                check(group, hits)
                if (
                    hits > total
                    or hits > seen[target,]
                    or any(total > seen[i,] for i in left)
                    or not self._passes(hits, total)
                ):
                    raise ContractError("Invalid rule support or confidence")
                yield left, _Rule(target, hits, total)

    @classmethod
    def load(cls, directory: Path, train: TrainBundle) -> Self:
        if not isinstance(train, TrainBundle):
            raise ContractError("Expected TrainBundle")
        metadata = ModelArtifactMetadata.load_for_train(
            directory / "model_metadata.json",
            train,
            model_id=cls.model_id,
            model_version=cls.model_version,
        )
        history = _snapshot(train)
        try:
            config = json.loads((directory / "fpgrowth.json").read_text(encoding="utf-8"))
            path = directory / "rules.npz"
            if (
                config["version"] != cls.model_version
                or config["users"] != history.mapping.shape[0]
                or config["input_fingerprint"] != history.fingerprint()
                or config["sha256"] != _digest(path)
            ):
                raise ContractError("Invalid FP-Growth checkpoint")
            model = cls(**config["params"])
            if config["params"] != model.params:
                raise ContractError("Missing FP-Growth parameters")
            with np.load(path, allow_pickle=False) as archive:
                model._state = model._build(
                    history, metadata, model._checked_rules(archive, history)
                )
            if type(config["rule_count"]) is not int or config["rule_count"] != model.rule_count:
                raise ContractError("Checkpoint rule count mismatch")
            return model
        except ContractError:
            raise
        except (ValueError, OSError, TypeError, KeyError, BadZipFile, EOFError) as exc:
            raise ContractError("Cannot read FP-Growth checkpoint") from exc
