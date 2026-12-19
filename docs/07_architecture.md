# Architecture & contracts
Dependency direction: data -> model adapters -> evaluator/experiment runner -> serving -> UI; models never import UI, runner or evaluator. Notebook calls package, not reverse.
- configs: JSON, dataset/protocol/models/experiments; resolved config canonical hash.
- data: raw/interim/processed ignored; manifest fingerprint split.
- Model API: D04 `Recommender` extends `Scorer` with `fit(train)`, `score(user_id,candidate_ids)`, capability, save/load. `model_metadata.json` records contract/model version and prepared bundle fingerprints; validate before restoring model state. Internal contiguous indices; public raw IDs. Batch API optional.
- Evaluation: shared `EvaluationBundle`, stable ranking helper, proposed common `recommend_with_fallback` and audit counts. Metric aggregation and full experiment runner belong to E01. See [D04 versioned contract](15_shared_data_contract.md), pending review.
- Run layout artifacts/<dataset>/<protocol>/<model>/<run_id>/{config.json,manifest.json,metrics.json,per_user.parquet,checkpoint/,logs/}; no artifacts in Git. Manifest includes code revision, dataset and split fingerprints, package lock hash, seed/device/timing. Demo only loads artifacts with matching IDs and schema; report missing model instead of fake output.
- reports contains reviewed aggregates, figures, methodology and final report. No raw IDs or demographics in public artifacts.
Interfaces versioned, any breaking change needs PM-approved decision + integration tests and migration. Module dirs are stable; new algorithms/configs add files without restructuring. This is a durable frame, not promise no changes ever.
