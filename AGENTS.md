# AI-assisted development rules

## Engineering philosophy

This is an academic Data Mining project, not an enterprise production platform. Implement the agreed algorithm correctly and satisfy its acceptance criteria. Prioritize mathematical correctness, data leakage prevention, shared contract compatibility, reproducibility and readability.

- Keep implementations as simple as reasonably possible. Preserve working implementations unless there is a concrete reason to change them. Do not invent additional requirements.
- Test important normal cases, meaningful edge cases and integration behavior. Do not pursue arbitrary coverage targets or require production-grade security or robustness mechanisms unless justified by explicit project requirements.
- Keep performance sufficient for MovieLens 1M. Avoid optimizing already adequate implementations. Respect the team's time, computing resources and AI token budget.
- Apply checks and review in proportion to the agreed task. Do not repeatedly audit completed work without evidence of a material defect or turn optional improvements and speculative risks into mandatory release gates.
- Fix actual correctness defects and normal-use failures. Briefly record worthwhile non-blocking improvements and continue. Stop when the agreed definition of done is satisfied.

## Definition of done

- The agreed method is implemented correctly and the intended objectives and acceptance criteria are satisfied.
- Shared contracts are respected and data leakage is prevented.
- Important correctness and integration tests pass.
- Performance is sufficient for the intended dataset.
- Results and implementation decisions are sufficiently documented for reproduction.

## Research and collaboration safeguards

Read README, relevant docs and contract before editing. Work on assigned task only; do not change shared schemas/splits/metrics silently. Do not overwrite others' work. Explain algorithm in your own words with paper references; human validates math, test cases and evidence. Never generate fake research results, fill metric placeholders, tune on test, download unlicensed data or send data/secrets to AI services. Keep train/test separated. Use real toy tests; do not disable checks to pass CI. Record AI suggestions and human verification in experiment note/PR. Ask for missing scope/contract decisions; flag assumptions. No autonomous merge or publish unless PM authorizes. Before completion run checks applicable to the agreed task and state what is unimplemented.
