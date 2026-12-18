# Quality gates
- Data: parser edgecases, ID maps, foreign keys, timestamp ties, split disjointness, train-only features, no future graph edges.
- Models: deterministic toy outputs, no NaN, shape/index alignment, score finite, empty history, serialization equivalence; formulas checked independently.
- Evaluation: hand-computed relevant sets and metrics, no seen items including low-rated ones, common eligible users, stable ties, no duplicates, missing predictions/fallback tracked.
- Integration: synthetic data end-to-end CPU test, artifact+manifest roundtrip, UI missing artifact, real 1M smoke before full run.
- Reproducibility: seeds, config, versions, dataset/split hash, hardware; rerun one benchmark from clean clone.
- Research DoD: paper references + formulas + implementation note; tests reviewed; val selection frozen; test results recorded without selective deletion; limitations and failure cases.
- PR gate: lint, tests, no tracked data/checkpoints/secrets, independent reviewer, linked task and evidence. CI runs bootstrap only until real tests added. No claim of implemented methods until verified.
