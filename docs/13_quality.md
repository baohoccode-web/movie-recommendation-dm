# Quality gates

## Mandatory release requirements

Follow [AGENTS.md](../AGENTS.md) and the agreed task acceptance criteria. Prevent data leakage, preserve train/validation/test isolation, shared contracts and fair comparison. Apply the relevant checks to the affected components and their integration. Reuse accepted evidence when it still applies, and repeat a check when changes affect the property it verifies. Documentation-only changes need consistency, link and diff checks. Existing automated tests and CI checks must remain enabled.

- Data: parser edge cases, ID maps, foreign keys, timestamp ties, split disjointness, train-only features, no future graph edges.
- Models: correct implementation, independently checked formulas, deterministic toy outputs (seeded where needed), no NaN, shape/index alignment, finite scores, empty history, serialization equivalence in normal intended usage.
- Evaluation: hand-computed relevant sets and metrics, no seen items including low-rated ones, common eligible users, stable ties, no duplicates, missing predictions/fallback tracked.
- Integration: D04 compatibility, E01 integration where applicable, synthetic data end-to-end CPU test, artifact+manifest roundtrip, UI missing artifact handling where applicable. Verify sufficient performance and complete a real 1M smoke before each model's first full run, using accepted evidence when applicable. Repeat the smoke for changes that affect its evidence.
- Reproducibility: seeds, config, versions, dataset/split hash, hardware and reproduction instructions/evidence. For R01 final release, as directed by PM, verify clean-clone locked setup, reproduce the D03 shared bundle and X02 analysis from the frozen X01 outputs, and smoke-test W01. The approved X01 benchmark remains the final research result.
- Research DoD: paper references, formulas, implementation note, reviewed tests, validation selection frozen before test evaluation, test results recorded without selective deletion, limitations and failure cases.
- PR gate: relevant regression checks, lint and existing CI tests, no tracked data/checkpoints/secrets, independent reviewer, linked task and evidence, PM merge approval. No claim of implemented methods until verified.

## Conditional or optional checks

Additional activities are justified by concrete evidence, project requirements or explicit owner approval:

- Additional adversarial testing, production-grade checkpoint hardening and extensive corruption or tampering scenarios beyond required contract checks.
- Multiple independent audit rounds, repeated clean-clone verification and additional coverage targets justified by the task.
- Detailed memory and allocator analysis, extensive scalability projections, marginal performance optimization and unrelated architectural refactoring.

Record worthwhile non-blocking improvements briefly. Arbitrary coverage targets and speculative risks do not create release gates.
