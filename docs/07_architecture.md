# Architecture & contracts
Dependency direction: data -> model adapters -> evaluator/experiment runner -> serving -> UI; models never import UI, runner or evaluator. Notebook calls package, not reverse.
- configs: JSON, dataset/protocol/models/experiments; resolved config canonical hash.
- data: raw/interim/processed ignored; manifest fingerprint split.
- Model API: fit(train bundle), score(user_id,candidate_ids) -> mapping raw item id to finite score, save/load agreed artifact. Model can internally use contiguous indices; IDs at API boundary raw. Never access test labels. Batch API optional.
- Evaluation: single candidate builder, stable ranking, metric aggregation; validates results, fallback adapter separate, report count. Python bootstrap contracts in src/movie_rec/contracts.py, ranking helper in evaluation/ranking.py. Extend with versioned contracts after common split spike; avoid duplicating.
- Run layout artifacts/<dataset>/<protocol>/<model>/<run_id>/{config.json,manifest.json,metrics.json,per_user.parquet,checkpoint/,logs/}; no artifacts in Git. Manifest includes code revision, dataset and split fingerprints, package lock hash, seed/device/timing. Demo only loads artifacts with matching IDs and schema; report missing model instead of fake output.
- reports contains reviewed aggregates, figures, methodology and final report. No raw IDs or demographics in public artifacts.
Interfaces versioned, any breaking change needs PM-approved decision + integration tests and migration. Module dirs are stable; new algorithms/configs add files without restructuring. This is a durable frame, not promise no changes ever.
